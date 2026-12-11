//! IRIS-050: independent, bounded record scanner. No geometry engine or vertex retention.
//! The unchanged Python scanner is the validation oracle; this entry point is opt-in.
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{BufReader, Read};

const BUFFER: usize = 4 * 1024 * 1024;
const MAX_FILE: u64 = 4 * 1024 * 1024 * 1024;
const MAX_CELLS: usize = 100_000;
const MAX_EDGES: usize = 2_000_000;

fn invalid(message: &str) -> PyErr {
    PyValueError::new_err(message.to_owned())
}
fn require(ok: bool, message: &str) -> PyResult<()> {
    if ok {
        Ok(())
    } else {
        Err(invalid(message))
    }
}
fn dtype(kind: u8) -> Option<u8> {
    Some(match kind {
        0 | 1 | 5 | 13 | 14 | 19 | 22 | 33 | 34 | 37 | 43 | 46 | 54 | 57 | 59 => 2,
        2 | 6 | 18 | 25 | 31 | 32 | 35 | 44 | 55 | 58 => 6,
        3 | 27 | 28 => 5,
        4 | 7..=12 | 17 | 45 | 56 => 0,
        15 | 16 | 47 | 48 | 49 => 3,
        23 | 26 | 38 | 52 => 1,
        _ => return None,
    })
}
fn element(kind: u8) -> Option<&'static str> {
    match kind {
        8 => Some("BOUNDARY"),
        9 => Some("PATH"),
        10 => Some("SREF"),
        11 => Some("AREF"),
        12 => Some("TEXT"),
        45 => Some("BOX"),
        _ => None,
    }
}
fn field(kind: u8) -> bool {
    matches!(kind, 13..=16 | 18 | 19 | 22 | 26..=28 | 33 | 46 | 48 | 49)
}
fn mask(kinds: &[u8]) -> u64 {
    kinds.iter().fold(0, |bits, k| bits | (1_u64 << k))
}
fn real8(data: &[u8]) -> PyResult<f64> {
    require(data.len() == 8, "GDS real needs eight bytes")?;
    let mantissa = data[1..].iter().fold(0_u64, |v, b| (v << 8) | u64::from(*b));
    let value = (mantissa as f64 / (1_u64 << 56) as f64) * 2_f64.powi(4 * (i32::from(data[0] & 127) - 64));
    // Python returns positive zero for all-zero encoding, including noncanonical signed zero otherwise.
    Ok(if data[0] & 128 != 0 { -value } else { value })
}
fn name(data: &[u8]) -> PyResult<String> {
    let end = data.iter().rposition(|b| *b != 0).map_or(0, |i| i + 1);
    let data = &data[..end];
    require(data.is_ascii(), "GDS name is not ASCII")?;
    require(!data.is_empty() && data.len() <= 256 && !data.contains(&0), "unsupported GDS name")?;
    String::from_utf8(data.to_vec()).map_err(|_| invalid("GDS name is not ASCII"))
}
fn u16be(data: &[u8]) -> u16 {
    u16::from_be_bytes([data[0], data[1]])
}
#[derive(Default)]
struct Element {
    kind: u8,
    seen: u64,
    path_type: u16,
    width: i32,
    layer: u16,
    datatype: u16,
    target: usize,
}
#[derive(Default)]
struct Inventory {
    records: BTreeMap<u8, u64>,
    elements: BTreeMap<&'static str, u64>,
    layers: BTreeMap<(u16, u16, &'static str), u64>,
    path_types: BTreeMap<u16, u64>,
    transforms: BTreeMap<u16, u64>,
    names: BTreeMap<String, usize>,
    strings: Vec<String>,
    cells: Vec<Option<BTreeSet<usize>>>,
    order: Vec<usize>,
    edges: usize,
}
impl Inventory {
    fn intern(&mut self, value: String) -> usize {
        if let Some(id) = self.names.get(&value) {
            return *id;
        }
        let id = self.strings.len();
        self.strings.push(value.clone());
        self.cells.push(None);
        self.names.insert(value, id);
        id
    }
    fn hierarchy(&self, py: Python<'_>, check: &Option<Py<PyAny>>) -> PyResult<(usize, Vec<String>)> {
        require(self.cells.iter().all(Option::is_some), "unresolved GDS cell references")?;
        let mut referenced = vec![false; self.cells.len()];
        let mut children = Vec::with_capacity(self.cells.len());
        for cell in &self.cells {
            let mut ids: Vec<_> = cell.as_ref().expect("validated cells").iter().copied().collect();
            ids.sort_unstable_by(|a, b| self.strings[*b].cmp(&self.strings[*a]));
            for id in &ids {
                referenced[*id] = true;
            }
            children.push(ids);
        }
        let mut color = vec![0_u8; self.cells.len()];
        let mut depth = vec![0_usize; self.cells.len()];
        for root in &self.order {
            if color[*root] == 2 {
                continue;
            }
            let mut stack = vec![(*root, false)];
            while let Some((node, leaving)) = stack.pop() {
                if leaving {
                    color[node] = 2;
                    depth[node] = 1 + children[node].iter().map(|c| depth[*c]).max().unwrap_or(0);
                    require(depth[node] <= 64, "GDS hierarchy exceeds the qualified depth of 64")?;
                } else if color[node] == 1 {
                    return Err(invalid("cyclic GDS hierarchy"));
                } else if color[node] != 2 {
                    color[node] = 1;
                    stack.push((node, true));
                    stack.extend(children[node].iter().map(|child| (*child, false)));
                }
            }
            callback(py, check)?;
        }
        let tops = self.names.iter().filter(|(_, id)| !referenced[**id]).map(|(s, _)| s.clone()).collect();
        Ok((depth.into_iter().max().unwrap_or(0), tops))
    }
    fn result(
        &self,
        py: Python<'_>,
        size: u64,
        units: (f64, f64),
        depth: usize,
        tops: Vec<String>,
    ) -> PyResult<Py<PyAny>> {
        let out = PyDict::new(py);
        out.set_item("schema", "iris.gds-inventory.v1")?;
        out.set_item("bytes", size)?;
        let unit = PyDict::new(py);
        unit.set_item("db_in_user", units.0)?;
        unit.set_item("db_meters", units.1)?;
        unit.set_item("user_unit_meters", units.1 / units.0)?;
        out.set_item("units", unit)?;
        out.set_item("cell_count", self.order.len())?;
        out.set_item("top_cells", tops)?;
        out.set_item("cell_names", self.names.keys().collect::<Vec<_>>())?;
        let records = PyDict::new(py);
        for (k, v) in &self.records {
            records.set_item(k.to_string(), v)?;
        }
        out.set_item("records", records)?;
        out.set_item("elements", &self.elements)?;
        let layers = PyList::empty(py);
        for ((l, d, k), count) in &self.layers {
            let row = PyDict::new(py);
            row.set_item("layer", l)?;
            row.set_item("datatype", d)?;
            row.set_item("kind", k)?;
            row.set_item("count", count)?;
            layers.append(row)?;
        }
        out.set_item("layers", layers)?;
        for (key, values) in [("path_types", &self.path_types), ("strans_flags", &self.transforms)] {
            let values_out = PyDict::new(py);
            for (k, v) in values {
                values_out.set_item(k.to_string(), v)?;
            }
            out.set_item(key, values_out)?;
        }
        out.set_item("unique_reference_edges", self.edges)?;
        out.set_item("max_hierarchy_depth", depth)?;
        out.set_item("annotation_policy", "TEXT is inventoried, not physical geometry")?;
        out.set_item(
            "unsupported_policy",
            "reject unknown records, absolute STRANS, zero/negative PATH widths and multiple XY",
        )?;
        Ok(out.into_any().unbind())
    }
}
fn callback(py: Python<'_>, check: &Option<Py<PyAny>>) -> PyResult<()> {
    py.check_signals()?;
    if let Some(check) = check {
        check.call0(py)?;
    }
    Ok(())
}

/// Scanner-only entry point. Actual-file use must run within the verified resource supervisor.
#[pyfunction]
#[pyo3(signature = (path, cancel_check=None, progress=None))]
pub fn inspect_gds_native(
    py: Python<'_>,
    path: String,
    cancel_check: Option<Py<PyAny>>,
    progress: Option<Py<PyAny>>,
) -> PyResult<Py<PyAny>> {
    let file = File::open(path)?;
    let size = file.metadata()?.len();
    require((30..=MAX_FILE).contains(&size), "GDS file must be nonempty and at most 4 GiB in this experiment")?;
    let mut reader = BufReader::with_capacity(BUFFER, file);
    let mut payload = vec![0_u8; 65530];
    let mut inv = Inventory::default();
    let mut current = None;
    let mut elem: Option<Element> = None;
    let mut pending = false;
    let mut units = None;
    let mut ended = false;
    let mut offset = 0_u64;
    let mut last_progress = 0;
    while offset < size {
        if offset - last_progress >= BUFFER as u64 {
            callback(py, &cancel_check)?;
            if let Some(say) = &progress {
                say.call1(py, (offset, size))?;
            }
            last_progress = offset;
        }
        require(offset + 4 <= size, "truncated GDS record header")?;
        let mut header = [0_u8; 4];
        reader.read_exact(&mut header)?;
        let length = u64::from(u16be(&header));
        let kind = header[2];
        let dt = header[3];
        if length < 4 || !length.is_multiple_of(2) || offset + length > size {
            return Err(invalid(&format!("invalid GDS record length at byte {offset}")));
        }
        if dtype(kind) != Some(dt) {
            return Err(invalid(&format!("unsupported GDS record/type {kind}/{dt} at byte {offset}")));
        }
        let n = length as usize - 4;
        let data = &mut payload[..n];
        require(
            !(dt == 0 && n != 0
                || matches!(dt, 1 | 2) && !n.is_multiple_of(2)
                || dt == 3 && !n.is_multiple_of(4)
                || dt == 5 && !n.is_multiple_of(8)),
            "invalid GDS payload length",
        )?;
        reader.read_exact(data)?;
        *inv.records.entry(kind).or_default() += 1;
        match kind {
            0 => require(offset == 0 && n == 2, "HEADER must be the first GDS record")?,
            3 => {
                require(units.is_none() && n == 16 && current.is_none(), "invalid GDS UNITS")?;
                let first = real8(&data[..8])?;
                let second = real8(&data[8..])?;
                require(
                    first > 0.0 && first <= 1.0 && second > 0.0 && second <= 1.0,
                    "invalid positive GDS database units",
                )?;
                units = Some((first, second));
            }
            5 => {
                require(current.is_none() && !pending && elem.is_none() && n == 24, "invalid nested GDS structure")?;
                pending = true;
            }
            6 => {
                require(pending && current.is_none(), "STRNAME outside BGNSTR")?;
                let value = name(data)?;
                let duplicate = inv.names.get(&value).is_some_and(|id| inv.cells[*id].is_some());
                require(!duplicate && inv.order.len() < MAX_CELLS, "duplicate structure or cell-count limit exceeded")?;
                let id = inv.intern(value);
                inv.cells[id] = Some(BTreeSet::new());
                inv.order.push(id);
                current = Some(id);
                pending = false;
            }
            8..=12 | 45 => {
                require(current.is_some() && elem.is_none(), "element outside structure or nested element")?;
                elem = Some(Element { kind, ..Element::default() });
                *inv.elements.entry(element(kind).expect("matched element")).or_default() += 1;
            }
            17 => {
                let e = elem.as_ref().ok_or_else(|| invalid("ENDEL without an element"))?;
                let required = match e.kind {
                    10 => mask(&[16, 18]),
                    11 => mask(&[16, 18, 19]),
                    12 => mask(&[13, 16, 22]),
                    45 => mask(&[13, 16, 46]),
                    _ => mask(&[13, 16, 14]),
                };
                require(e.seen & required == required, "incomplete GDS element")?;
                if e.kind == 9 {
                    require(e.width > 0, "zero/absolute negative PATH width is not qualified; geometry refused")?;
                    require(
                        e.path_type != 4 || e.seen & mask(&[48, 49]) == mask(&[48, 49]),
                        "custom PATH requires both end extensions",
                    )?;
                    *inv.path_types.entry(e.path_type).or_default() += 1;
                }
                if matches!(e.kind, 8 | 9 | 45) {
                    *inv.layers.entry((e.layer, e.datatype, element(e.kind).expect("element"))).or_default() += 1;
                }
                if matches!(e.kind, 10 | 11) {
                    let cell = inv.cells[current.expect("element requires structure")].as_mut().expect("declared cell");
                    if cell.insert(e.target) {
                        inv.edges += 1;
                        require(inv.edges <= MAX_EDGES, "unique reference-graph edge limit exceeded")?;
                    }
                }
                elem = None;
            }
            7 => {
                require(current.is_some() && elem.is_none() && !pending, "incomplete structure before ENDSTR")?;
                current = None;
            }
            4 => {
                require(
                    current.is_none() && !pending && elem.is_none() && offset + length == size,
                    "incomplete library or trailing GDS bytes",
                )?;
                ended = true;
            }
            _ => {
                if let Some(e) = elem.as_mut() {
                    if field(kind) {
                        require(
                            e.seen & (1_u64 << kind) == 0,
                            "duplicate element field or unsupported multiple XY records",
                        )?;
                        e.seen |= 1_u64 << kind;
                    }
                    match kind {
                        13 | 14 | 22 | 33 | 46 => {
                            require(n == 2, "invalid layer/type field")?;
                            let value = u16be(data);
                            match kind {
                                13 => e.layer = value,
                                14 | 22 | 46 => e.datatype = value,
                                _ => {
                                    require(matches!(value, 0 | 1 | 2 | 4), "unsupported PATH end style")?;
                                    e.path_type = value;
                                }
                            }
                        }
                        15 => {
                            require(n == 4, "invalid PATH width")?;
                            e.width = i32::from_be_bytes(data[..4].try_into().expect("length"));
                        }
                        16 => {
                            require(
                                n.is_multiple_of(8)
                                    && (!matches!(e.kind, 10 | 12) || n == 8)
                                    && (e.kind != 11 || n == 24),
                                "invalid XY point count",
                            )?;
                            if matches!(e.kind, 8 | 45) {
                                require(n >= 32 && data[..8] == data[n - 8..], "BOUNDARY/BOX is not closed")?;
                            }
                            if e.kind == 9 {
                                require(n >= 16, "PATH needs at least two points")?;
                            }
                            if e.kind == 45 {
                                require(n == 40, "BOX needs exactly five closed points")?;
                            }
                        }
                        18 => {
                            let value = name(data)?;
                            require(
                                inv.names.len() < MAX_CELLS || inv.names.contains_key(&value),
                                "referenced-cell name limit exceeded",
                            )?;
                            e.target = inv.intern(value);
                        }
                        19 => {
                            require(
                                n == 4 && (u16be(data) as i16) > 0 && (u16be(&data[2..]) as i16) > 0,
                                "invalid AREF column/row count",
                            )?;
                        }
                        26 => {
                            require(n == 2, "invalid STRANS")?;
                            let flags = u16be(data);
                            require(
                                e.kind == 12 || flags & !0x8000 == 0,
                                "absolute/reserved STRANS flags are not qualified; reference refused",
                            )?;
                            *inv.transforms.entry(flags).or_default() += 1;
                        }
                        27 | 28 => {
                            let v = real8(data)?;
                            require(
                                v.is_finite() && (kind != 27 || v > 0.0 && v <= 1e6),
                                "invalid magnification/angle",
                            )?;
                        }
                        48 | 49 => require(n == 4, "invalid PATH extension")?,
                        _ => (),
                    }
                } else if field(kind) {
                    return Err(invalid("element field outside an element"));
                }
            }
        }
        offset += length;
    }
    callback(py, &cancel_check)?;
    require(
        ended && units.is_some() && [0, 1, 2].iter().all(|k| inv.records.get(k) == Some(&1)) && !inv.order.is_empty(),
        "incomplete GDS library",
    )?;
    let (depth, tops) = inv.hierarchy(py, &cancel_check)?;
    inv.result(py, size, units.expect("validated units"), depth, tops)
}
