//! FBX model import for `InsertService:LoadAsset` on FBX uploads (binary FBX
//! 7.x, as Blender and most tools write it).
//!
//! What Roblox's importer makes of an FBX upload, and what this reproduces:
//! a Model holding one MeshPart per mesh node, named after the node, with
//! empty nodes becoming Models and child meshes nested under their parent.
//! Every MeshPart is re-centred on its own bounding box (its CFrame sits at
//! the box centre, Size = the box). Units: one metre in the file (after the
//! node transforms and the file's UnitScaleFactor, which counts centimetres)
//! is one stud; axes: the file's Y-up space turned 180° about Y. Those rules
//! were checked against Place A' gun packs, whose generator records where
//! the uploaded meshes ended up (Shared/GunMeshes: same sizes and centres,
//! "turned 180 degrees about Y"). Materials give the part its Color; an
//! embedded texture (Video content) becomes the MeshPart's TextureID.
//!
//! Skinned files (a Skin deformer with clusters, as Blender writes for an
//! armature plus Armature-modifier meshes) are read as a rig: the limb nodes
//! become `Rig::bones` with their bind frames, each skinned mesh node carries
//! its per-vertex weights, and `mesh_v4_skinned` writes the mesh with its
//! bones and weights so a MeshPart can be driven by Bone instances.

use std::collections::{HashMap, HashSet};
use std::io::Read;

use glam::{DMat4, DVec3, Mat3, Vec2, Vec3};

#[derive(Debug, Clone)]
#[allow(dead_code)] // every FBX property type is parsed; not all are read
pub enum Prop {
    Int(i64),
    Float(f64),
    Bool(bool),
    Str(Vec<u8>),
    Raw(Vec<u8>),
    Floats(Vec<f64>),
    Ints(Vec<i64>),
}

impl Prop {
    pub(crate) fn as_f64(&self) -> Option<f64> {
        match self {
            Prop::Int(i) => Some(*i as f64),
            Prop::Float(f) => Some(*f),
            _ => None,
        }
    }
    pub(crate) fn as_i64(&self) -> Option<i64> {
        match self {
            Prop::Int(i) => Some(*i),
            Prop::Float(f) => Some(*f as i64),
            _ => None,
        }
    }
    pub(crate) fn as_str(&self) -> Option<&[u8]> {
        match self {
            Prop::Str(s) => Some(s),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Node {
    pub name: String,
    pub props: Vec<Prop>,
    pub kids: Vec<Node>,
}

impl Node {
    pub(crate) fn child(&self, name: &str) -> Option<&Node> {
        self.kids.iter().find(|k| k.name == name)
    }
    pub(crate) fn children<'a>(&'a self, name: &'a str) -> impl Iterator<Item = &'a Node> + 'a {
        self.kids.iter().filter(move |k| k.name == name)
    }
    /// Properties70 entries: name → values after the 4 header fields.
    pub(crate) fn props70(&self) -> HashMap<String, Vec<Prop>> {
        let mut out = HashMap::new();
        if let Some(p) = self.child("Properties70") {
            for e in p.children("P") {
                if let Some(Prop::Str(n)) = e.props.first() {
                    out.insert(
                        String::from_utf8_lossy(n).into_owned(),
                        e.props.iter().skip(4).cloned().collect(),
                    );
                }
            }
        }
        out
    }
}

const MAGIC: &[u8] = b"Kaydara FBX Binary  \0";

pub fn is_fbx(bytes: &[u8]) -> bool {
    bytes.starts_with(MAGIC) || bytes.starts_with(b"; FBX")
}

struct Reader<'a> {
    b: &'a [u8],
    wide: bool,
}

impl Reader<'_> {
    fn u32(&self, o: usize) -> Result<u32, String> {
        self.b
            .get(o..o + 4)
            .map(|s| u32::from_le_bytes(s.try_into().unwrap()))
            .ok_or_else(|| "FBX: truncated".to_string())
    }
    fn u64(&self, o: usize) -> Result<u64, String> {
        self.b
            .get(o..o + 8)
            .map(|s| u64::from_le_bytes(s.try_into().unwrap()))
            .ok_or_else(|| "FBX: truncated".to_string())
    }
    fn slice(&self, o: usize, n: usize) -> Result<&[u8], String> {
        self.b
            .get(o..o.checked_add(n).ok_or("FBX: bad length")?)
            .ok_or_else(|| "FBX: truncated".to_string())
    }

    /// One node record at `o`; None for the null record that ends a list.
    fn node(&self, o: usize, depth: usize) -> Result<(Option<Node>, usize), String> {
        if depth > 64 {
            return Err("FBX: nodes nested too deeply".into());
        }
        let (end, nprops, mut o) = if self.wide {
            (self.u64(o)? as usize, self.u64(o + 8)? as usize, o + 24)
        } else {
            (self.u32(o)? as usize, self.u32(o + 4)? as usize, o + 12)
        };
        let name_len = *self.b.get(o).ok_or("FBX: truncated")? as usize;
        o += 1;
        if end == 0 {
            return Ok((None, o + name_len));
        }
        if end > self.b.len() || end < o {
            return Err("FBX: node runs past the end of the file".into());
        }
        let name = String::from_utf8_lossy(self.slice(o, name_len)?).into_owned();
        o += name_len;
        let mut props = Vec::with_capacity(nprops.min(64));
        for _ in 0..nprops {
            let t = *self.b.get(o).ok_or("FBX: truncated")?;
            o += 1;
            let (p, n) = self.prop(t, o)?;
            props.push(p);
            o += n;
        }
        let mut kids = Vec::new();
        while o < end {
            let (k, next) = self.node(o, depth + 1)?;
            o = next;
            match k {
                Some(k) => kids.push(k),
                None => break,
            }
        }
        Ok((Some(Node { name, props, kids }), end))
    }

    fn prop(&self, t: u8, o: usize) -> Result<(Prop, usize), String> {
        let f = |n: usize| self.slice(o, n);
        Ok(match t {
            b'Y' => (
                Prop::Int(i16::from_le_bytes(f(2)?.try_into().unwrap()) as i64),
                2,
            ),
            b'C' => (Prop::Bool(f(1)?[0] != 0), 1),
            b'I' => (
                Prop::Int(i32::from_le_bytes(f(4)?.try_into().unwrap()) as i64),
                4,
            ),
            b'F' => (
                Prop::Float(f32::from_le_bytes(f(4)?.try_into().unwrap()) as f64),
                4,
            ),
            b'D' => (
                Prop::Float(f64::from_le_bytes(f(8)?.try_into().unwrap())),
                8,
            ),
            b'L' => (Prop::Int(i64::from_le_bytes(f(8)?.try_into().unwrap())), 8),
            b'S' | b'R' => {
                let n = self.u32(o)? as usize;
                let s = self.slice(o + 4, n)?.to_vec();
                (
                    if t == b'S' {
                        Prop::Str(s)
                    } else {
                        Prop::Raw(s)
                    },
                    4 + n,
                )
            }
            b'f' | b'd' | b'l' | b'i' | b'b' => {
                let count = self.u32(o)? as usize;
                let enc = self.u32(o + 4)?;
                let clen = self.u32(o + 8)? as usize;
                let raw = self.slice(o + 12, clen)?;
                let elem = match t {
                    b'f' | b'i' => 4,
                    b'd' | b'l' => 8,
                    _ => 1,
                };
                let data = if enc == 1 {
                    let mut out = Vec::with_capacity(count.saturating_mul(elem).min(1 << 28));
                    flate2::read::ZlibDecoder::new(raw)
                        .read_to_end(&mut out)
                        .map_err(|e| format!("FBX: bad compressed array: {e}"))?;
                    out
                } else {
                    raw.to_vec()
                };
                if data.len() < count.saturating_mul(elem) {
                    return Err("FBX: array shorter than its count".into());
                }
                let p = match t {
                    b'f' => Prop::Floats(
                        data.chunks_exact(4)
                            .take(count)
                            .map(|c| f32::from_le_bytes(c.try_into().unwrap()) as f64)
                            .collect(),
                    ),
                    b'd' => Prop::Floats(
                        data.chunks_exact(8)
                            .take(count)
                            .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
                            .collect(),
                    ),
                    b'i' => Prop::Ints(
                        data.chunks_exact(4)
                            .take(count)
                            .map(|c| i32::from_le_bytes(c.try_into().unwrap()) as i64)
                            .collect(),
                    ),
                    b'l' => Prop::Ints(
                        data.chunks_exact(8)
                            .take(count)
                            .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
                            .collect(),
                    ),
                    _ => Prop::Ints(data.iter().take(count).map(|b| *b as i64).collect()),
                };
                (p, 12 + clen)
            }
            other => return Err(format!("FBX: unknown property type {:?}", other as char)),
        })
    }
}

/// Parses a binary FBX file into its top-level nodes.
pub fn parse(bytes: &[u8]) -> Result<(u32, Vec<Node>), String> {
    if bytes.starts_with(b"; FBX") {
        return Err("ASCII FBX files aren't supported (export as binary FBX)".into());
    }
    if !bytes.starts_with(MAGIC) || bytes.len() < 27 {
        return Err("not an FBX file".into());
    }
    let version = u32::from_le_bytes(bytes[23..27].try_into().unwrap());
    let r = Reader {
        b: bytes,
        wide: version >= 7500,
    };
    let mut o = 27;
    let mut top = Vec::new();
    while o + 13 < bytes.len() {
        let (n, next) = r.node(o, 0)?;
        match n {
            Some(n) => top.push(n),
            None => break,
        }
        o = next;
    }
    Ok((version, top))
}

/// Triangle geometry in Roblox space (studs), de-indexed, UVs top-left origin.
#[derive(Debug, Clone, Default)]
pub struct Geometry {
    pub positions: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    pub uvs: Vec<Vec2>,
    /// The file's control point (vertex) each corner came from, one per
    /// position; empty for geometry that did not come from an FBX. Skin
    /// weights are stored per control point.
    pub corner_vertex: Vec<u32>,
}

#[derive(Debug, Clone)]
pub struct ImportNode {
    pub name: String,
    /// Index of the parent node in the list (None: the top Model).
    pub parent: Option<usize>,
    pub mesh: Option<Geometry>,
    pub color: Option<[f32; 3]>,
    /// Embedded texture bytes (PNG / JPEG / ...) and file name.
    pub texture: Option<(String, Vec<u8>)>,
    /// Set when this node is a skeleton bone of a skinned file: its index in
    /// `Rig::bones`. `import` still lists such nodes (as it always listed
    /// empty nodes); `import_rig` callers turn them into Bones instead.
    pub bone: Option<usize>,
    /// Skin weights when this mesh is bound to the file's skeleton.
    pub skin: Option<MeshSkin>,
}

/// A skeleton bone (an FBX limb node) with its bind frame in the space of
/// the meshes' positions (Roblox axes, studs): rotation without scale, and
/// position. Bones are listed parents first and have unique names.
#[derive(Debug, Clone)]
pub struct RigBone {
    pub name: String,
    /// Index of the parent bone in `Rig::bones` (None: a root bone).
    pub parent: Option<usize>,
    pub rot: Mat3,
    pub pos: Vec3,
}

/// One mesh's skin weights: per FBX control point, the influences as
/// (bone index into `Rig::bones`, weight).
#[derive(Debug, Clone, Default)]
pub struct MeshSkin {
    pub weights: Vec<Vec<(u32, f32)>>,
}

/// An FBX file's nodes plus, for a skinned file, its skeleton.
#[derive(Debug, Clone)]
pub struct Rig {
    pub nodes: Vec<ImportNode>,
    pub bones: Vec<RigBone>,
}

pub(crate) fn vec3_prop(p: &HashMap<String, Vec<Prop>>, name: &str, default: DVec3) -> DVec3 {
    match p.get(name) {
        Some(v) if v.len() >= 3 => DVec3::new(
            v[0].as_f64().unwrap_or(default.x),
            v[1].as_f64().unwrap_or(default.y),
            v[2].as_f64().unwrap_or(default.z),
        ),
        _ => default,
    }
}

/// Euler angles (degrees) in FBX's default XYZ order: X applied first.
fn euler(deg: DVec3) -> DMat4 {
    euler_ordered(deg, 0)
}

/// Euler angles (degrees) in an FBX RotationOrder (0 XYZ, 1 XZY, 2 YZX,
/// 3 YXZ, 4 ZXY, 5 ZYX): the order's first axis is applied first.
pub(crate) fn euler_ordered(deg: DVec3, order: i64) -> DMat4 {
    let r = deg * (std::f64::consts::PI / 180.0);
    let (x, y, z) = (DMat4::from_rotation_x(r.x), DMat4::from_rotation_y(r.y), DMat4::from_rotation_z(r.z));
    match order {
        1 => y * z * x,
        2 => x * z * y,
        3 => z * x * y,
        4 => y * x * z,
        5 => x * y * z,
        _ => z * y * x,
    }
}

/// A node's local transform (translation, pre-rotation, rotation in the
/// node's RotationOrder, scaling and their pivots, as FBX defines them).
/// The RotationOrder counts only with RotationActive set, as in the FBX SDK
/// (Studio's animation import, measured: a ZYX order without
/// RotationActive is read as XYZ; crates/rustudio-core/src/fbx_anim.rs).
pub(crate) fn local_matrix(p: &HashMap<String, Vec<Prop>>) -> DMat4 {
    let active = p.get("RotationActive").and_then(|v| v.first()?.as_i64()).unwrap_or(0) != 0;
    let order = if active { p.get("RotationOrder").and_then(|v| v.first()?.as_i64()).unwrap_or(0) } else { 0 };
    let t = vec3_prop(p, "Lcl Translation", DVec3::ZERO);
    let r = vec3_prop(p, "Lcl Rotation", DVec3::ZERO);
    let s = vec3_prop(p, "Lcl Scaling", DVec3::ONE);
    let pre = vec3_prop(p, "PreRotation", DVec3::ZERO);
    let post = vec3_prop(p, "PostRotation", DVec3::ZERO);
    let roff = vec3_prop(p, "RotationOffset", DVec3::ZERO);
    let rpiv = vec3_prop(p, "RotationPivot", DVec3::ZERO);
    let soff = vec3_prop(p, "ScalingOffset", DVec3::ZERO);
    let spiv = vec3_prop(p, "ScalingPivot", DVec3::ZERO);
    DMat4::from_translation(t)
        * DMat4::from_translation(roff)
        * DMat4::from_translation(rpiv)
        * euler(pre)
        * euler_ordered(r, order)
        * euler(post).inverse()
        * DMat4::from_translation(-rpiv)
        * DMat4::from_translation(soff)
        * DMat4::from_translation(spiv)
        * DMat4::from_scale(s)
        * DMat4::from_translation(-spiv)
}

fn floats(n: Option<&Node>) -> Vec<f64> {
    match n.and_then(|n| n.props.first()) {
        Some(Prop::Floats(v)) => v.clone(),
        _ => Vec::new(),
    }
}

fn ints(n: Option<&Node>) -> Vec<i64> {
    match n.and_then(|n| n.props.first()) {
        Some(Prop::Ints(v)) => v.clone(),
        _ => Vec::new(),
    }
}

fn text(n: Option<&Node>) -> String {
    n.and_then(|n| n.props.first())
        .and_then(|p| p.as_str())
        .map(|s| String::from_utf8_lossy(s).into_owned())
        .unwrap_or_default()
}

/// A per-corner value from a LayerElement (normals or UVs).
fn layer_value(
    mapping: &str,
    reference: &str,
    index: &[i64],
    corner: usize,
    vertex: usize,
    polygon: usize,
) -> Option<usize> {
    let i = match mapping {
        "ByPolygonVertex" => corner,
        "ByVertice" | "ByVertex" => vertex,
        "ByPolygon" => polygon,
        "AllSame" => 0,
        _ => corner,
    };
    if reference == "IndexToDirect" || reference == "Index" {
        index.get(i).and_then(|v| usize::try_from(*v).ok())
    } else {
        Some(i)
    }
}

/// Triangles of a Geometry node, transformed by `m` (normals by its rotation).
fn geometry(g: &Node, m: DMat4) -> Geometry {
    let verts = floats(g.child("Vertices"));
    let poly = ints(g.child("PolygonVertexIndex"));
    let nl = g.child("LayerElementNormal");
    let (n_map, n_ref) = (
        text(nl.and_then(|l| l.child("MappingInformationType"))),
        text(nl.and_then(|l| l.child("ReferenceInformationType"))),
    );
    let normals = floats(nl.and_then(|l| l.child("Normals")));
    let n_index = ints(nl.and_then(|l| l.child("NormalsIndex")));
    let ul = g.child("LayerElementUV");
    let (u_map, u_ref) = (
        text(ul.and_then(|l| l.child("MappingInformationType"))),
        text(ul.and_then(|l| l.child("ReferenceInformationType"))),
    );
    let uvs = floats(ul.and_then(|l| l.child("UV")));
    let u_index = ints(ul.and_then(|l| l.child("UVIndex")));
    let nm = m.inverse().transpose();
    let pos = |v: usize| -> Option<Vec3> {
        let p = DVec3::new(
            *verts.get(v * 3)?,
            *verts.get(v * 3 + 1)?,
            *verts.get(v * 3 + 2)?,
        );
        Some(m.transform_point3(p).as_vec3())
    };
    let mut out = Geometry::default();
    let mut face: Vec<(usize, usize)> = Vec::new(); // (vertex, corner)
    let mut polygon = 0;
    for (corner, raw) in poly.iter().enumerate() {
        let last = *raw < 0;
        let v = if last {
            (-raw - 1) as usize
        } else {
            *raw as usize
        };
        face.push((v, corner));
        if !last {
            continue;
        }
        for k in 1..face.len().saturating_sub(1) {
            let tri = [face[0], face[k], face[k + 1]];
            let ps: Option<Vec<Vec3>> = tri.iter().map(|(v, _)| pos(*v)).collect();
            let Some(ps) = ps else { continue };
            let flat = (ps[1] - ps[0]).cross(ps[2] - ps[0]).normalize_or_zero();
            for (j, (v, c)) in tri.iter().enumerate() {
                out.positions.push(ps[j]);
                out.corner_vertex.push(*v as u32);
                let n = layer_value(&n_map, &n_ref, &n_index, *c, *v, polygon)
                    .and_then(|i| {
                        Some(DVec3::new(
                            *normals.get(i * 3)?,
                            *normals.get(i * 3 + 1)?,
                            *normals.get(i * 3 + 2)?,
                        ))
                    })
                    .map(|n| nm.transform_vector3(n).as_vec3().normalize_or_zero())
                    .unwrap_or(flat);
                out.normals.push(n);
                let uv = layer_value(&u_map, &u_ref, &u_index, *c, *v, polygon)
                    .and_then(|i| {
                        Some(Vec2::new(
                            *uvs.get(i * 2)? as f32,
                            1.0 - *uvs.get(i * 2 + 1)? as f32,
                        ))
                    })
                    .unwrap_or(Vec2::ZERO);
                out.uvs.push(uv);
            }
        }
        face.clear();
        polygon += 1;
    }
    out
}

/// The nodes Roblox's importer would make from an FBX file.
///
/// In a skinned file the skeleton's limb nodes are flagged in
/// [`ImportNode::bone`]; [`import_rig`] also returns the bones and weights.
pub fn import(bytes: &[u8]) -> Result<Vec<ImportNode>, String> {
    import_rig(bytes).map(|r| r.nodes)
}

/// The object's third property (a Model's subtype: Mesh, Null, LimbNode, …;
/// a Deformer's: Skin, Cluster, …).
fn kind_of<'a>(by_id: &HashMap<i64, &'a Node>, id: i64) -> &'a [u8] {
    by_id
        .get(&id)
        .copied()
        .and_then(|n| n.props.get(2))
        .and_then(|p| p.as_str())
        .unwrap_or_default()
}

fn is_kind(by_id: &HashMap<i64, &Node>, id: i64, kind: &str) -> bool {
    kind_of(by_id, id) == kind.as_bytes()
}

fn is_limb_kind(kind: &[u8]) -> bool {
    kind == b"LimbNode" || kind == b"Limb" || kind == b"Root"
}

/// `import`, plus the skeleton and skin weights of a skinned file.
pub fn import_rig(bytes: &[u8]) -> Result<Rig, String> {
    let (_, top) = parse(bytes)?;
    let find = |name: &str| top.iter().find(|n| n.name == name);
    let objects = find("Objects").ok_or("FBX: no Objects section")?;
    // Unit scale: the file counts centimetres × UnitScaleFactor; a metre is a stud.
    let unit = find("GlobalSettings")
        .map(|g| g.props70())
        .and_then(|p| p.get("UnitScaleFactor").and_then(|v| v.first()?.as_f64()))
        .unwrap_or(1.0);
    let to_roblox = DMat4::from_rotation_y(std::f64::consts::PI)
        * DMat4::from_scale(DVec3::splat(unit / 100.0));

    let mut by_id: HashMap<i64, &Node> = HashMap::new();
    for o in &objects.kids {
        if let Some(id) = o.props.first().and_then(|p| p.as_i64()) {
            by_id.insert(id, o);
        }
    }
    // Object-object links: child → parent, and parent → children (in file order).
    let mut parent: HashMap<i64, i64> = HashMap::new();
    let mut children: HashMap<i64, Vec<i64>> = HashMap::new();
    if let Some(c) = find("Connections") {
        for l in c.children("C") {
            let (Some(a), Some(b)) = (
                l.props.get(1).and_then(|p| p.as_i64()),
                l.props.get(2).and_then(|p| p.as_i64()),
            ) else {
                continue;
            };
            parent.entry(a).or_insert(b);
            children.entry(b).or_default().push(a);
        }
    }
    let is = |id: i64, class: &str| by_id.get(&id).is_some_and(|n| n.name == class);
    let obj_name = |n: &Node| -> String {
        let raw = n.props.get(1).and_then(|p| p.as_str()).unwrap_or_default();
        let s = raw.split(|b| *b == 0).next().unwrap_or_default();
        String::from_utf8_lossy(s).into_owned()
    };

    // Skin clusters: Geometry ← Deformer "Skin" ← Deformer "Cluster" ← the
    // bone's Model. A cluster lists the control points its bone moves, their
    // weights, and TransformLink: the bone's world matrix when it was bound.
    struct Cluster<'a> {
        geo: i64,
        bone: Option<i64>,
        link: Option<DMat4>,
        node: &'a Node,
    }
    let mut clusters: Vec<Cluster> = Vec::new();
    for o in &objects.kids {
        if o.name != "Deformer" {
            continue;
        }
        let Some(id) = o.props.first().and_then(|p| p.as_i64()) else { continue };
        if !is_kind(&by_id, id, "Cluster") {
            continue;
        }
        let Some(skin) = parent.get(&id).copied() else { continue };
        if !is_kind(&by_id, skin, "Skin") {
            continue;
        }
        let Some(geo) = parent.get(&skin).copied() else { continue };
        let bone = children
            .get(&id)
            .and_then(|v| v.iter().copied().find(|c| is(*c, "Model")));
        let link = <[f64; 16]>::try_from(floats(o.child("TransformLink")))
            .ok()
            .map(|a| DMat4::from_cols_array(&a));
        clusters.push(Cluster { geo, bone, link, node: o });
    }
    let has_skin = clusters.iter().any(|c| c.bone.is_some());
    let cluster_bones: HashSet<i64> = clusters.iter().filter_map(|c| c.bone).collect();

    let mut out = Vec::new();
    // Per output node: its FBX id, FBX world matrix, geometry id, limb-ness.
    let mut node_ids: Vec<i64> = Vec::new();
    let mut node_world: Vec<DMat4> = Vec::new();
    let mut node_geo: Vec<Option<i64>> = Vec::new();
    let mut node_limb: Vec<bool> = Vec::new();
    // Depth-first from the root (id 0) through Model nodes.
    let mut stack: Vec<(i64, Option<usize>, DMat4)> = children
        .get(&0)
        .map(|v| {
            v.iter()
                .rev()
                .filter(|c| is(**c, "Model"))
                .map(|c| (*c, None, DMat4::IDENTITY))
                .collect()
        })
        .unwrap_or_default();
    while let Some((id, up, parent_m)) = stack.pop() {
        let node = by_id[&id];
        let props = node.props70();
        let world = parent_m * local_matrix(&props);
        let kids = children.get(&id).cloned().unwrap_or_default();
        let geo_id = kids.iter().copied().find(|k| is(*k, "Geometry"));
        let geo = geo_id.map(|g| geometry(by_id[&g], to_roblox * world));
        let mut color = None;
        let mut texture = None;
        if let Some(mat) = kids.iter().find(|k| is(**k, "Material")) {
            let mp = by_id[mat].props70();
            if let Some(c) = mp.get("DiffuseColor").filter(|c| c.len() >= 3) {
                color = Some([
                    c[0].as_f64().unwrap_or(1.0) as f32,
                    c[1].as_f64().unwrap_or(1.0) as f32,
                    c[2].as_f64().unwrap_or(1.0) as f32,
                ]);
            }
            // Material ← Texture ← Video (embedded Content).
            for t in children
                .get(mat)
                .into_iter()
                .flatten()
                .filter(|t| is(**t, "Texture"))
            {
                for v in children
                    .get(t)
                    .into_iter()
                    .flatten()
                    .filter(|v| is(**v, "Video"))
                {
                    let vn = by_id[v];
                    if let Some(Prop::Raw(bytes)) =
                        vn.child("Content").and_then(|c| c.props.first())
                    {
                        if !bytes.is_empty() {
                            texture = Some((text(vn.child("RelativeFilename")), bytes.clone()));
                        }
                    }
                }
            }
        }
        let kind_mesh = geo.as_ref().is_some_and(|g| !g.positions.is_empty());
        out.push(ImportNode {
            name: obj_name(node),
            parent: up,
            mesh: if kind_mesh { geo } else { None },
            color,
            texture,
            bone: None,
            skin: None,
        });
        node_ids.push(id);
        node_world.push(world);
        node_geo.push(geo_id);
        node_limb.push(
            has_skin
                && geo_id.is_none()
                && (cluster_bones.contains(&id) || is_limb_kind(kind_of(&by_id, id))),
        );
        let me = out.len() - 1;
        for k in kids.iter().rev().filter(|k| is(**k, "Model")) {
            stack.push((*k, Some(me), world));
        }
    }
    if out.is_empty() {
        return Err("FBX: no models in the file".into());
    }

    // The skeleton: every limb node, parents first (the walk above is
    // depth-first). A bone takes its bind frame from the cluster that links
    // it; one no mesh is weighted to follows its parent's bind frame by the
    // nodes' own relative transform.
    let mut bones: Vec<RigBone> = Vec::new();
    if has_skin {
        let links: HashMap<i64, DMat4> =
            clusters.iter().filter_map(|c| Some((c.bone?, c.link?))).collect();
        let mut bind: Vec<DMat4> = Vec::new(); // per bone, in FBX world space
        let mut bone_of_node: HashMap<i64, usize> = HashMap::new();
        let mut seen: HashSet<String> = HashSet::new();
        for i in 0..out.len() {
            if !node_limb[i] {
                continue;
            }
            // The nearest bone above: (its node, its bone index).
            let mut up = out[i].parent;
            let above = loop {
                match up {
                    Some(j) => match out[j].bone {
                        Some(b) => break Some((j, b)),
                        None => up = out[j].parent,
                    },
                    None => break None,
                }
            };
            let bind_i = match links.get(&node_ids[i]) {
                Some(m) => *m,
                None => match above {
                    Some((j, b)) => bind[b] * node_world[j].inverse() * node_world[i],
                    None => node_world[i],
                },
            };
            let m = to_roblox * bind_i;
            let axis = |c: DVec3, fallback: Vec3| {
                let v = c.normalize_or_zero();
                if v == DVec3::ZERO { fallback } else { v.as_vec3() }
            };
            let rot = Mat3::from_cols(
                axis(m.x_axis.truncate(), Vec3::X),
                axis(m.y_axis.truncate(), Vec3::Y),
                axis(m.z_axis.truncate(), Vec3::Z),
            );
            let pos = m.w_axis.truncate().as_vec3();
            let idx = bones.len();
            let mut name = out[i].name.clone();
            if name.is_empty() {
                name = format!("Bone_{idx}");
            }
            if !seen.insert(name.clone()) {
                let mut k = 2;
                loop {
                    let candidate = format!("{name}_{k}");
                    if seen.insert(candidate.clone()) {
                        name = candidate;
                        break;
                    }
                    k += 1;
                }
            }
            out[i].name = name.clone();
            out[i].bone = Some(idx);
            bone_of_node.insert(node_ids[i], idx);
            bind.push(bind_i);
            bones.push(RigBone { name, parent: above.map(|(_, b)| b), rot, pos });
        }

        // Per-mesh weights, by control point.
        for i in 0..out.len() {
            let Some(gid) = node_geo[i] else { continue };
            if out[i].mesh.is_none() {
                continue;
            }
            let n_points = floats(by_id[&gid].child("Vertices")).len() / 3;
            let mut weights: Vec<Vec<(u32, f32)>> = vec![Vec::new(); n_points];
            for c in clusters.iter().filter(|c| c.geo == gid) {
                let Some(b) = c.bone.and_then(|b| bone_of_node.get(&b).copied()) else {
                    continue;
                };
                let idx = ints(c.node.child("Indexes"));
                let w = floats(c.node.child("Weights"));
                for (k, &vi) in idx.iter().enumerate() {
                    let (Some(&wt), Ok(vi)) = (w.get(k), usize::try_from(vi)) else { continue };
                    if wt > 0.0 && vi < n_points {
                        weights[vi].push((b as u32, wt as f32));
                    }
                }
            }
            if weights.iter().any(|v| !v.is_empty()) {
                out[i].skin = Some(MeshSkin { weights });
            }
        }
    }
    Ok(Rig { nodes: out, bones })
}

/// A Roblox "version 2.00" mesh holding de-indexed triangles.
pub fn mesh_v2(g: &Geometry) -> Vec<u8> {
    let n = g.positions.len();
    let mut b = Vec::with_capacity(32 + n * 36 + (n / 3) * 12);
    b.extend_from_slice(b"version 2.00\n");
    b.extend_from_slice(&12u16.to_le_bytes());
    b.push(36);
    b.push(12);
    b.extend_from_slice(&(n as u32).to_le_bytes());
    b.extend_from_slice(&((n / 3) as u32).to_le_bytes());
    for i in 0..n {
        let p = g.positions[i];
        let nn = g.normals.get(i).copied().unwrap_or(Vec3::Y);
        let uv = g.uvs.get(i).copied().unwrap_or(Vec2::ZERO);
        for f in [p.x, p.y, p.z, nn.x, nn.y, nn.z, uv.x, uv.y, 0.0] {
            b.extend_from_slice(&f.to_le_bytes());
        }
    }
    for t in 0..n / 3 {
        for k in 0..3 {
            b.extend_from_slice(&((t * 3 + k) as u32).to_le_bytes());
        }
    }
    b
}

/// A Roblox "version 4.01" skinned mesh: `g`'s triangles (one vertex per
/// corner), every bone of `bones` with its bind frame, and each corner's
/// weights from `skin` (the four strongest influences, as u8 weights summing
/// to 255; a corner with none follows bone 0). Faces are cut into subsets of
/// at most 26 bones, the most a subset's bone table holds. Layout as read by
/// `mesh::parse` (header, 40-byte vertices, 8-byte envelopes, faces, LOD
/// offsets, bones, names, subsets).
pub fn mesh_v4_skinned(g: &Geometry, skin: &MeshSkin, bones: &[RigBone]) -> Vec<u8> {
    const SUBSET_BONES: usize = 26;
    if bones.is_empty() {
        return mesh_v2(g);
    }
    let corners = g.positions.len() / 3 * 3;
    let faces = corners / 3;

    // Per corner: four (bone, weight) slots, strongest first, weights sum 255.
    let mut env: Vec<[(u16, u8); 4]> = Vec::with_capacity(corners);
    for c in 0..corners {
        let v = g.corner_vertex.get(c).map_or(c, |&v| v as usize);
        let mut inf: Vec<(u32, f32)> = skin
            .weights
            .get(v)
            .map(|w| {
                w.iter()
                    .copied()
                    .filter(|&(b, w)| (b as usize) < bones.len() && w.is_finite() && w > 0.0)
                    .collect()
            })
            .unwrap_or_default();
        inf.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        inf.truncate(4);
        let sum: f32 = inf.iter().map(|x| x.1).sum();
        let mut slots = [(0u16, 0u8); 4];
        if inf.is_empty() || sum <= 0.0 {
            slots[0] = (0, 255);
        } else {
            let mut total = 0u32;
            for (k, &(b, w)) in inf.iter().enumerate() {
                let q = ((w / sum) * 255.0).floor().clamp(0.0, 255.0) as u32;
                slots[k] = (b as u16, q as u8);
                total += q;
            }
            // The strongest slot takes the rounding remainder, so the
            // weights sum to exactly 255 (the renderer does not renormalise).
            slots[0].1 += 255u32.saturating_sub(total) as u8;
        }
        env.push(slots);
    }

    // Subsets: runs of faces whose bones fit one 26-entry table.
    struct Subset {
        first: usize,
        faces: usize,
        table: Vec<u16>,
    }
    let face_bones = |f: usize| -> Vec<u16> {
        let mut v: Vec<u16> = Vec::new();
        for c in f * 3..f * 3 + 3 {
            for &(b, w) in &env[c] {
                if w > 0 && !v.contains(&b) {
                    v.push(b);
                }
            }
        }
        v
    };
    let finish = |first: usize, count: usize, mut table: Vec<u16>| {
        table.sort_unstable();
        Subset { first, faces: count, table }
    };
    let mut subsets: Vec<Subset> = Vec::new();
    let mut cur: Vec<u16> = Vec::new();
    let mut first = 0usize;
    for f in 0..faces {
        let fb = face_bones(f);
        let mut merged = cur.clone();
        for b in &fb {
            if !merged.contains(b) {
                merged.push(*b);
            }
        }
        if merged.len() > SUBSET_BONES && f > first {
            subsets.push(finish(first, f - first, std::mem::take(&mut cur)));
            first = f;
            merged = fb;
        }
        cur = merged;
    }
    if faces > 0 {
        subsets.push(finish(first, faces - first, cur));
    }

    let mut names: Vec<u8> = Vec::new();
    let mut name_at: Vec<u32> = Vec::with_capacity(bones.len());
    for b in bones {
        name_at.push(names.len() as u32);
        names.extend(b.name.bytes().filter(|&c| c != 0));
        names.push(0);
    }

    let u16b = |o: &mut Vec<u8>, v: u16| o.extend_from_slice(&v.to_le_bytes());
    let u32b = |o: &mut Vec<u8>, v: u32| o.extend_from_slice(&v.to_le_bytes());
    let f32b = |o: &mut Vec<u8>, v: f32| o.extend_from_slice(&v.to_le_bytes());

    let mut o = Vec::with_capacity(24 + corners * 48 + faces * 12 + bones.len() * 60);
    o.extend_from_slice(b"version 4.01\n");
    u16b(&mut o, 24); // header size
    u16b(&mut o, 0); // LOD type
    u32b(&mut o, corners as u32);
    u32b(&mut o, faces as u32);
    u16b(&mut o, 2); // LOD offsets: one level, [0, faces]
    u16b(&mut o, bones.len() as u16);
    u32b(&mut o, names.len() as u32);
    u16b(&mut o, subsets.len() as u16);
    o.push(0); // high-quality LODs
    o.push(0);
    for c in 0..corners {
        let p = g.positions[c];
        let n = g.normals.get(c).copied().unwrap_or(Vec3::Y);
        let uv = g.uvs.get(c).copied().unwrap_or(Vec2::ZERO);
        for f in [p.x, p.y, p.z, n.x, n.y, n.z, uv.x, uv.y] {
            f32b(&mut o, f);
        }
        o.extend_from_slice(&[0, 0, 0, 0]); // tangent
        o.extend_from_slice(&[255, 255, 255, 255]); // colour
    }
    // Envelopes, in vertex order: the subsets are consecutive face runs and
    // each corner is its own vertex, so walking the subsets walks the vertices.
    for s in &subsets {
        for c in s.first * 3..(s.first + s.faces) * 3 {
            let slots = env[c];
            let local = |b: u16| s.table.iter().position(|&t| t == b).unwrap_or(0) as u8;
            let first_local = local(slots[0].0);
            for &(b, w) in &slots {
                o.push(if w > 0 { local(b) } else { first_local });
            }
            for &(_, w) in &slots {
                o.push(w);
            }
        }
    }
    for c in 0..corners as u32 {
        u32b(&mut o, c);
    }
    u32b(&mut o, 0);
    u32b(&mut o, faces as u32);
    for (i, b) in bones.iter().enumerate() {
        u32b(&mut o, name_at[i]);
        let parent = b.parent.filter(|&p| p < bones.len()).map_or(0xFFFF, |p| p as u16);
        u16b(&mut o, parent);
        u16b(&mut o, parent); // LOD parent
        f32b(&mut o, 0.0); // culling
        for row in 0..3 {
            for col in 0..3 {
                f32b(&mut o, b.rot.col(col)[row]);
            }
        }
        for f in [b.pos.x, b.pos.y, b.pos.z] {
            f32b(&mut o, f);
        }
    }
    o.extend_from_slice(&names);
    for s in &subsets {
        u32b(&mut o, s.first as u32);
        u32b(&mut o, s.faces as u32);
        u32b(&mut o, (s.first * 3) as u32);
        u32b(&mut o, (s.faces * 3) as u32);
        u32b(&mut o, s.table.len() as u32);
        for k in 0..SUBSET_BONES {
            u16b(&mut o, s.table.get(k).copied().unwrap_or(0));
        }
    }
    o
}

// A tiny binary-FBX writer (nodes with properties and children).
struct N {
    name: &'static str,
    props: Vec<Prop>,
    kids: Vec<N>,
}
fn n(name: &'static str, props: Vec<Prop>, kids: Vec<N>) -> N {
    N { name, props, kids }
}
fn write(node: &N, out: &mut Vec<u8>) {
    let start = out.len();
    out.extend_from_slice(&[0; 12]);
    out.push(node.name.len() as u8);
    out.extend_from_slice(node.name.as_bytes());
    let props_at = out.len();
    for p in &node.props {
        match p {
            Prop::Int(i) => {
                out.push(b'L');
                out.extend_from_slice(&i.to_le_bytes());
            }
            Prop::Float(f) => {
                out.push(b'D');
                out.extend_from_slice(&f.to_le_bytes());
            }
            Prop::Str(s) => {
                out.push(b'S');
                out.extend_from_slice(&(s.len() as u32).to_le_bytes());
                out.extend_from_slice(s);
            }
            Prop::Floats(v) => {
                out.push(b'd');
                out.extend_from_slice(&(v.len() as u32).to_le_bytes());
                out.extend_from_slice(&0u32.to_le_bytes());
                out.extend_from_slice(&((v.len() * 8) as u32).to_le_bytes());
                for f in v {
                    out.extend_from_slice(&f.to_le_bytes());
                }
            }
            Prop::Ints(v) => {
                out.push(b'i');
                out.extend_from_slice(&(v.len() as u32).to_le_bytes());
                out.extend_from_slice(&0u32.to_le_bytes());
                out.extend_from_slice(&((v.len() * 4) as u32).to_le_bytes());
                for i in v {
                    out.extend_from_slice(&(*i as i32).to_le_bytes());
                }
            }
            _ => {}
        }
    }
    let prop_len = (out.len() - props_at) as u32;
    for k in &node.kids {
        write(k, out);
    }
    if !node.kids.is_empty() {
        out.extend_from_slice(&[0; 13]);
    }
    let end = out.len() as u32;
    out[start..start + 4].copy_from_slice(&end.to_le_bytes());
    out[start + 4..start + 8].copy_from_slice(&(node.props.len() as u32).to_le_bytes());
    out[start + 8..start + 12].copy_from_slice(&prop_len.to_le_bytes());
}

/// A small binary FBX (7.4) for the self-test: a group "Pack" holding one box
/// mesh "Crate" of `size_cm` centimetres, moved `at_cm` from the origin.
pub fn sample(size_cm: [f64; 3], at_cm: [f64; 3]) -> Vec<u8> {
    let s = |t: &str| Prop::Str(t.as_bytes().to_vec());
    let class_name = |name: &str, class: &str| {
        Prop::Str([name.as_bytes(), b"\x00\x01", class.as_bytes()].concat())
    };
    let p70 = |name: &str, v: [f64; 3]| {
        n(
            "P",
            vec![
                s(name),
                s("Lcl Translation"),
                s(""),
                s("A"),
                Prop::Float(v[0]),
                Prop::Float(v[1]),
                Prop::Float(v[2]),
            ],
            vec![],
        )
    };
    let h = size_cm.map(|v| v * 0.5);
    let mut verts = Vec::new();
    for z in [-1.0, 1.0] {
        for y in [-1.0, 1.0] {
            for x in [-1.0, 1.0] {
                verts.extend_from_slice(&[x * h[0], y * h[1], z * h[2]]);
            }
        }
    }
    // Six quads (the last index of each polygon is stored as -(i+1)).
    let quads: [[i64; 4]; 6] = [
        [0, 2, 3, 1],
        [4, 5, 7, 6],
        [0, 1, 5, 4],
        [2, 6, 7, 3],
        [0, 4, 6, 2],
        [1, 3, 7, 5],
    ];
    let poly: Vec<i64> = quads
        .iter()
        .flat_map(|q| [q[0], q[1], q[2], -(q[3] + 1)])
        .collect();
    let top = vec![
        n(
            "GlobalSettings",
            vec![],
            vec![n(
                "Properties70",
                vec![],
                vec![n(
                    "P",
                    vec![
                        s("UnitScaleFactor"),
                        s("double"),
                        s("Number"),
                        s(""),
                        Prop::Float(1.0),
                    ],
                    vec![],
                )],
            )],
        ),
        n(
            "Objects",
            vec![],
            vec![
                n(
                    "Geometry",
                    vec![Prop::Int(10), class_name("Crate", "Geometry"), s("Mesh")],
                    vec![
                        n("Vertices", vec![Prop::Floats(verts)], vec![]),
                        n("PolygonVertexIndex", vec![Prop::Ints(poly)], vec![]),
                    ],
                ),
                n(
                    "Model",
                    vec![Prop::Int(20), class_name("Crate", "Model"), s("Mesh")],
                    vec![n(
                        "Properties70",
                        vec![],
                        vec![p70("Lcl Translation", at_cm)],
                    )],
                ),
                n(
                    "Model",
                    vec![Prop::Int(30), class_name("Pack", "Model"), s("Null")],
                    vec![],
                ),
            ],
        ),
        n(
            "Connections",
            vec![],
            vec![
                n("C", vec![s("OO"), Prop::Int(10), Prop::Int(20)], vec![]),
                n("C", vec![s("OO"), Prop::Int(20), Prop::Int(30)], vec![]),
                n("C", vec![s("OO"), Prop::Int(30), Prop::Int(0)], vec![]),
            ],
        ),
    ];
    let mut out = Vec::new();
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&[0x1a, 0x00]);
    out.extend_from_slice(&7400u32.to_le_bytes());
    for t in &top {
        write(t, &mut out);
    }
    out.extend_from_slice(&[0; 13]);
    out
}

/// A tiny skinned FBX for tests: a triangle "Body" bound to a three-bone
/// chain Root → Arm → Hand (Root and Arm have clusters; Hand has none, so
/// its bind frame follows Arm's). Centimetres: Arm sits 100 up, Hand 200.
#[cfg(test)]
pub(crate) fn skinned_sample() -> Vec<u8> {
    let s = |t: &str| Prop::Str(t.as_bytes().to_vec());
    let named = |name: &str, class: &str| {
        Prop::Str([name.as_bytes(), b"\x00\x01", class.as_bytes()].concat())
    };
    let lcl_translation = |v: [f64; 3]| {
        n(
            "Properties70",
            vec![],
            vec![n(
                "P",
                vec![
                    s("Lcl Translation"),
                    s("Lcl Translation"),
                    s(""),
                    s("A"),
                    Prop::Float(v[0]),
                    Prop::Float(v[1]),
                    Prop::Float(v[2]),
                ],
                vec![],
            )],
        )
    };
    let model = |id: i64, name: &str, kind: &str, kids: Vec<N>| {
        n("Model", vec![Prop::Int(id), named(name, "Model"), s(kind)], kids)
    };
    let identity_at = |x: f64, y: f64, z: f64| {
        Prop::Floats(vec![
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, x, y, z, 1.0,
        ])
    };
    let cluster = |id: i64, link_y: f64, idx: Vec<i64>, w: Vec<f64>| {
        n(
            "Deformer",
            vec![Prop::Int(id), named("", "SubDeformer"), s("Cluster")],
            vec![
                n("Indexes", vec![Prop::Ints(idx)], vec![]),
                n("Weights", vec![Prop::Floats(w)], vec![]),
                n("Transform", vec![identity_at(0.0, 0.0, 0.0)], vec![]),
                n("TransformLink", vec![identity_at(0.0, link_y, 0.0)], vec![]),
            ],
        )
    };
    let link = |src: i64, dst: i64| n("C", vec![s("OO"), Prop::Int(src), Prop::Int(dst)], vec![]);
    let top = vec![
        n(
            "Objects",
            vec![],
            vec![
                n(
                    "Geometry",
                    vec![Prop::Int(10), named("Body", "Geometry"), s("Mesh")],
                    vec![
                        n(
                            "Vertices",
                            vec![Prop::Floats(vec![0.0, 0.0, 0.0, 100.0, 0.0, 0.0, 0.0, 100.0, 0.0])],
                            vec![],
                        ),
                        n("PolygonVertexIndex", vec![Prop::Ints(vec![0, 1, -3])], vec![]),
                    ],
                ),
                model(20, "Body", "Mesh", vec![]),
                model(40, "Root", "LimbNode", vec![]),
                model(41, "Arm", "LimbNode", vec![lcl_translation([0.0, 100.0, 0.0])]),
                model(42, "Hand", "LimbNode", vec![lcl_translation([0.0, 100.0, 0.0])]),
                n("Deformer", vec![Prop::Int(50), named("", "Deformer"), s("Skin")], vec![]),
                cluster(51, 0.0, vec![0, 1], vec![1.0, 0.25]),
                cluster(52, 100.0, vec![1, 2], vec![0.75, 1.0]),
            ],
        ),
        n(
            "Connections",
            vec![],
            vec![
                link(10, 20),
                link(20, 0),
                link(40, 0),
                link(41, 40),
                link(42, 41),
                link(50, 10),
                link(51, 50),
                link(52, 50),
                link(40, 51),
                link(41, 52),
            ],
        ),
    ];
    let mut out = Vec::new();
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&[0x1a, 0x00]);
    out.extend_from_slice(&7400u32.to_le_bytes());
    for t in &top {
        write(t, &mut out);
    }
    out.extend_from_slice(&[0; 13]);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bone(name: &str, parent: Option<usize>, pos: Vec3) -> RigBone {
        RigBone { name: name.into(), parent, rot: Mat3::IDENTITY, pos }
    }

    #[test]
    fn skinned_fbx_is_read_as_a_rig() {
        let rig = import_rig(&skinned_sample()).unwrap();
        let names: Vec<&str> = rig.bones.iter().map(|b| b.name.as_str()).collect();
        assert_eq!(names, ["Root", "Arm", "Hand"]);
        assert_eq!(rig.bones.iter().map(|b| b.parent).collect::<Vec<_>>(), [None, Some(0), Some(1)]);
        // 100 cm up is one stud; the file's Y-up space is turned 180° about Y.
        assert!((rig.bones[1].pos - Vec3::new(0.0, 1.0, 0.0)).length() < 1e-4);
        // Hand has no cluster: Arm's bind frame plus its own offset.
        assert!((rig.bones[2].pos - Vec3::new(0.0, 2.0, 0.0)).length() < 1e-4);
        assert!((rig.bones[0].rot.x_axis - Vec3::new(-1.0, 0.0, 0.0)).length() < 1e-4);
        assert_eq!(rig.nodes.iter().filter(|n| n.bone.is_some()).count(), 3);
        let body = rig.nodes.iter().find(|n| n.name == "Body").unwrap();
        assert!(body.mesh.is_some());
        assert_eq!(body.mesh.as_ref().unwrap().corner_vertex, [0, 1, 2]);
        let w = &body.skin.as_ref().unwrap().weights;
        assert_eq!(w.len(), 3);
        assert_eq!(w[0], [(0, 1.0)]);
        assert_eq!(w[1], [(0, 0.25), (1, 0.75)]);
        assert_eq!(w[2], [(1, 1.0)]);
        // `import` still lists every node, bones flagged, as before.
        assert_eq!(import(&skinned_sample()).unwrap().len(), rig.nodes.len());
    }

    #[test]
    fn unskinned_fbx_has_no_bones() {
        let rig = import_rig(&sample([100.0, 100.0, 100.0], [0.0, 0.0, 0.0])).unwrap();
        assert!(rig.bones.is_empty());
        assert!(rig.nodes.iter().all(|n| n.bone.is_none() && n.skin.is_none()));
    }

    #[test]
    fn skinned_mesh_round_trips_through_the_parser() {
        let g = Geometry {
            positions: vec![
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(0.0, 1.0, 0.0),
                Vec3::new(0.0, 1.0, 0.0),
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(1.0, 1.0, 0.0),
            ],
            normals: vec![Vec3::Z; 6],
            uvs: vec![Vec2::ZERO; 6],
            corner_vertex: vec![0, 1, 2, 2, 1, 3],
        };
        let skin = MeshSkin {
            weights: vec![
                vec![(0, 1.0)],
                vec![(0, 0.25), (1, 0.75)],
                vec![(1, 1.0)],
                vec![], // unweighted: follows bone 0
            ],
        };
        let bones = [bone("Root", None, Vec3::ZERO), bone("Arm", Some(0), Vec3::new(0.0, 1.0, 0.0))];
        let bytes = mesh_v4_skinned(&g, &skin, &bones);
        let (mesh, _) = crate::mesh::parse_for_upload(&bytes).unwrap();
        assert_eq!(mesh.positions, g.positions);
        let s = mesh.skin.unwrap();
        assert_eq!(s.bones.len(), 2);
        assert_eq!(s.bones[0].name, "Root");
        assert_eq!(s.bones[0].parent, None);
        assert_eq!(s.bones[1].name, "Arm");
        assert_eq!(s.bones[1].parent, Some(0));
        assert_eq!(s.bones[1].pos, Vec3::new(0.0, 1.0, 0.0));
        for ws in &s.vertex_weights {
            assert_eq!(ws.iter().map(|&w| w as u32).sum::<u32>(), 255);
        }
        // Corner 1 is control point 1: strongest bone first.
        assert_eq!(s.corner_bones[1][0], 1);
        assert!((s.corner_weights[1].iter().sum::<f32>() - 1.0).abs() < 1e-4);
        assert!((s.corner_weights[1][0] - 0.75).abs() < 0.01);
        // Corner 5 is control point 3, which has no weights.
        assert_eq!(s.corner_bones[5][0], 0);
        assert!((s.corner_weights[5][0] - 1.0).abs() < 1e-4);
    }

    #[test]
    fn skinned_mesh_with_many_bones_is_split_into_subsets() {
        // 30 triangles, triangle k bound to bone k: more than one subset's 26.
        let n = 30usize;
        let mut positions = Vec::new();
        for k in 0..n {
            let x = k as f32;
            positions.extend([Vec3::new(x, 0.0, 0.0), Vec3::new(x + 1.0, 0.0, 0.0), Vec3::new(x, 1.0, 0.0)]);
        }
        let g = Geometry {
            normals: vec![Vec3::Z; positions.len()],
            uvs: vec![Vec2::ZERO; positions.len()],
            corner_vertex: (0..positions.len() as u32).collect(),
            positions,
        };
        let skin = MeshSkin {
            weights: (0..n * 3).map(|c| vec![((c / 3) as u32, 1.0)]).collect(),
        };
        let bones: Vec<RigBone> = (0..n)
            .map(|k| bone(&format!("B{k}"), k.checked_sub(1), Vec3::new(k as f32, 0.0, 0.0)))
            .collect();
        let bytes = mesh_v4_skinned(&g, &skin, &bones);
        // Two subsets: the header's subset count is the u16 at body offset 20.
        let body = &bytes[b"version 4.01\n".len()..];
        assert_eq!(u16::from_le_bytes([body[20], body[21]]), 2);
        let (mesh, _) = crate::mesh::parse_for_upload(&bytes).unwrap();
        let s = mesh.skin.unwrap();
        assert_eq!(s.bones.len(), n);
        for c in 0..n * 3 {
            assert_eq!(s.corner_bones[c][0] as usize, c / 3, "corner {c}");
            assert!((s.corner_weights[c][0] - 1.0).abs() < 1e-4);
        }
    }

    #[test]
    fn sample_round_trip() {
        let nodes = import(&sample([200.0, 100.0, 300.0], [500.0, 0.0, 0.0])).unwrap();
        assert_eq!(nodes.len(), 2);
        assert_eq!(nodes[0].name, "Pack");
        assert!(nodes[0].mesh.is_none());
        assert_eq!(nodes[1].parent, Some(0));
        let g = nodes[1].mesh.as_ref().unwrap();
        assert_eq!(g.positions.len(), 36);
        let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
        for p in &g.positions {
            lo = lo.min(*p);
            hi = hi.max(*p);
        }
        assert!(((hi - lo) - Vec3::new(2.0, 1.0, 3.0)).abs().max_element() < 1e-4);
        assert!(
            (((hi + lo) * 0.5) - Vec3::new(-5.0, 0.0, 0.0))
                .abs()
                .max_element()
                < 1e-4
        );
    }

    /// Every Place A gun pack on this machine: each imported piece matches
    /// the size and (180°-turned) centre Shared/GunMeshes recorded for it.
    /// (Mag pieces, placed from a separate mag model, are left out: dingo,
    /// kuda, vesper and vmp's disagree about X rotation and no Studio import
    /// says which side is right.)
    #[test]
    fn place_a_all_gun_packs() {
        let home = crate::paths::home();
        let root = home.join("code/active/games/roblox/T7Zombies");
        let Ok(spec) = std::fs::read_to_string(root.join("src/Shared/GunMeshes.luau")) else {
            return;
        };
        let v3 = |s: &str| -> Vec3 {
            let n: Vec<f32> = s.split(',').map(|x| x.trim().parse().unwrap()).collect();
            Vec3::new(n[0], n[1], n[2])
        };
        let mut bad = Vec::new();
        let mut checked = 0;
        let mut model = String::new();
        let mut nodes: Option<Vec<ImportNode>> = None;
        for line in spec.lines() {
            let t = line.trim();
            if let Some(name) = t.strip_suffix("{").and_then(|x| x.split_once(" = { pack")).map(|x| x.0) {
                model = name.trim().to_string();
                let p = root.join(format!("tools/guns/out/gun_mesh/fbx/pack_{model}.fbx"));
                nodes = std::fs::read(&p).ok().map(|b| import(&b).unwrap());
                continue;
            }
            let (Some(nodes), true) = (&nodes, t.starts_with("{ \"")) else {
                continue;
            };
            let piece = t.split('"').nth(1).unwrap();
            if t.split('"').nth(3) == Some("mag") {
                continue;
            }
            let vecs: Vec<&str> = t.split("Vector3.new(").skip(1).map(|s| s.split(')').next().unwrap()).collect();
            let (centre, size) = (v3(vecs[0]), v3(vecs[1]));
            let Some(n) = nodes.iter().find(|n| n.name == piece) else {
                bad.push(format!("{model}/{piece}: missing"));
                continue;
            };
            let g = n.mesh.as_ref().unwrap();
            let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
            for p in &g.positions {
                lo = lo.min(*p);
                hi = hi.max(*p);
            }
            let want_c = Vec3::new(-centre.x, centre.y, -centre.z);
            let (gs, gc) = (hi - lo, (hi + lo) * 0.5);
            if (gs - size).abs().max_element() > 2e-3 || (gc - want_c).abs().max_element() > 2e-3 {
                bad.push(format!("{model}/{piece}: size {gs} want {size}, centre {gc} want {want_c}"));
            }
            checked += 1;
        }
        assert!(bad.is_empty(), "{checked} checked; {}", bad.join("\n"));
    }

    /// Place A' sample gun pack, when it's on this machine: the imported
    /// pieces match the centres and sizes its generator recorded.
    #[test]
    fn place_a_sample_pack() {
        let path = crate::paths::home()
            .join("code/active/games/roblox/T7Zombies/tools/guns/out/gun_mesh/fbx/pack_argus.fbx");
        let Ok(bytes) = std::fs::read(&path) else {
            return;
        };
        let nodes = import(&bytes).unwrap();
        assert_eq!(nodes.len(), 18);
        let first = nodes.iter().find(|n| n.name == "argus__01").unwrap();
        let g = first.mesh.as_ref().unwrap();
        let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
        for p in &g.positions {
            lo = lo.min(*p);
            hi = hi.max(*p);
        }
        let size = hi - lo;
        let centre = (hi + lo) * 0.5;
        // Shared/GunMeshes: argus__01 centre (-0.00122, 0.29795, -0.54663), size (0.13553, 0.42168, 1.25919),
        // in gun space; the upload is that turned 180° about Y.
        assert!(
            (size - Vec3::new(0.13553, 0.42168, 1.25919))
                .abs()
                .max_element()
                < 1e-3,
            "{size}"
        );
        assert!(
            (centre - Vec3::new(0.00122, 0.29795, 0.54663))
                .abs()
                .max_element()
                < 1e-3,
            "{centre}"
        );
    }
}
