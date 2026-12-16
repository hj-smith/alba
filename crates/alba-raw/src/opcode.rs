//! DNG 第 7 章。操作列表的字节序独立于 TIFF 容器。
use alba_model::{AlbaError, Result};
use serde::{Deserialize, Serialize};

/// 列表中一条操作，保留版本、标志和顺序。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Opcode {
    /// DNG 操作号。
    pub id: u32,
    /// 最低 DNG 版本，四个大端字节。
    pub version: u32,
    /// 可选和预览跳过标志。
    pub flags: u32,
    /// 解析后的负载。
    pub operation: Operation,
}

/// 列表 3 操作，未解释的操作保留全部字节。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Operation {
    /// 直线投影畸变，中心顺序为 x、y。
    WarpRectilinear {
        planes: Vec<WarpPlane>,
        center: [f64; 2],
    },
    /// 增益网格。
    GainMap(GainMap),
    /// 未知操作原文。
    Unknown(Vec<u8>),
}

/// 单个平面的径向、切向参数。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WarpPlane {
    /// kr0 至 kr3。
    pub radial: [f64; 4],
    /// kt0、kt1。
    pub tangential: [f64; 2],
}

/// 增益图。坐标和间隔对按垂直、水平顺序。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GainMap {
    /// 上左下右，像素。
    pub area: [u32; 4],
    /// 起始平面。
    pub plane: u32,
    /// 作用平面数。
    pub planes: u32,
    /// 行列步长。
    pub pitch: [u32; 2],
    /// 网格行列数。
    pub points: [u32; 2],
    /// 归一化网格间距。
    pub spacing: [f64; 2],
    /// 归一化网格原点。
    pub origin: [f64; 2],
    /// 每个网格点的增益个数。
    pub map_planes: u32,
    /// 行优先，平面交错。
    pub gains: Vec<f32>,
}

struct Reader<'a>(&'a [u8]);
fn invalid() -> AlbaError {
    AlbaError::Decode("OpcodeList3 负载长度或维度不符".into())
}
impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let (v, rest) = self.0.split_at_checked(n).ok_or_else(invalid)?;
        self.0 = rest;
        Ok(v)
    }
    fn u(&mut self) -> Result<u32> {
        Ok(u32::from_be_bytes(
            self.take(4)?.try_into().expect("四字节"),
        ))
    }
    fn f(&mut self) -> Result<f64> {
        Ok(f64::from_be_bytes(
            self.take(8)?.try_into().expect("八字节"),
        ))
    }
    fn parse(mut self, id: u32) -> Result<Operation> {
        let op = match id {
            1 => {
                let n = self.u()? as usize;
                if n == 0 || self.0.len() != n * 48 + 16 {
                    return Err(invalid());
                }
                let mut planes = Vec::with_capacity(n);
                for _ in 0..n {
                    planes.push(WarpPlane {
                        radial: [self.f()?, self.f()?, self.f()?, self.f()?],
                        tangential: [self.f()?, self.f()?],
                    });
                }
                Operation::WarpRectilinear {
                    planes,
                    center: [self.f()?, self.f()?],
                }
            }
            9 => {
                let area = [self.u()?, self.u()?, self.u()?, self.u()?];
                let (plane, planes) = (self.u()?, self.u()?);
                let pitch = [self.u()?, self.u()?];
                let points = [self.u()?, self.u()?];
                let spacing = [self.f()?, self.f()?];
                let origin = [self.f()?, self.f()?];
                let map_planes = self.u()?;
                let size = [points[0], points[1], map_planes]
                    .into_iter()
                    .try_fold(4usize, |s, x| s.checked_mul(x as usize))
                    .ok_or_else(invalid)?;
                if size == 0 || self.0.len() != size {
                    return Err(invalid());
                }
                let gains = self
                    .0
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| f32::from_be_bytes(*b))
                    .collect();
                Operation::GainMap(GainMap {
                    area,
                    plane,
                    planes,
                    pitch,
                    points,
                    spacing,
                    origin,
                    map_planes,
                    gains,
                })
            }
            _ => Operation::Unknown(self.0.to_vec()),
        };
        Ok(op)
    }
}

/// 从 DNG 51022 标签读取操作序列，不解像素。
pub fn parse_opcode_list3(bytes: &[u8]) -> Result<Vec<Opcode>> {
    let mut reader = Reader(bytes);
    let mut ops = Vec::new();
    if !bytes.is_empty() {
        for _ in 0..reader.u()? {
            let (id, version, flags, len) = (reader.u()?, reader.u()?, reader.u()?, reader.u()?);
            let operation = Reader(reader.take(len as usize)?).parse(id)?;
            ops.push(Opcode {
                id,
                version,
                flags,
                operation,
            });
        }
    }
    Ok(ops)
}

#[test]
fn gain_map_and_unknown_in_order() {
    let mut bytes: Vec<_> = [
        2u32, 55, 1, 2, 0, 9, 0x01030000, 1, 84, 1, 2, 5, 8, 0, 3, 2, 2, 1, 2,
    ]
    .into_iter()
    .flat_map(u32::to_be_bytes)
    .collect();
    bytes.extend(
        [0.25f64, 0.75, 0., 0.5]
            .into_iter()
            .flat_map(f64::to_be_bytes),
    );
    bytes.extend(1u32.to_be_bytes());
    bytes.extend([1.25f32, 2.].into_iter().flat_map(f32::to_be_bytes));
    let ops = parse_opcode_list3(&bytes).unwrap();
    assert_eq!(ops[0].operation, Operation::Unknown(vec![]));
    let Operation::GainMap(g) = &ops[1].operation else {
        panic!()
    };
    assert_eq!(g.gains, [1.25, 2.]);
    assert_eq!(g.area, [1, 2, 5, 8]);
    assert_eq!(g.spacing, [0.25, 0.75]);
    bytes.pop();
    assert!(parse_opcode_list3(&bytes).is_err());
}
