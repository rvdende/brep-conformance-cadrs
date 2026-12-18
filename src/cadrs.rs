//! brep-conformance's `Kernel` over cadrs's: the `cadrs-adapter` binary serves it as the
//! protocol on stdin and stdout.

use std::f64::consts::TAU;

use brep_protocol::{Kernel, Refusal, model, model::Primitive, profile};
use cadrs_kernel::native::tol;
use cadrs_kernel::{
    Axis, BodyId, BodyKind, BoolOp, Bspline3, ChamferMeasure, ChamferOpts, ChamferSpec, Curve2,
    DefaultKernel, DistanceLocation, DistanceTarget, DraftSpec, EdgeId, Extent, FaceId, FaceInput,
    FilletLaw, FilletProfile, FilletSize, FilletSpec, Kernel as _, KernelError, LoftEnd,
    LoftSection, LoftSpec, Loop, Motion, OffsetSpec, OpResult, PathCurve, Plane, PointClass,
    Profile, ProjVisibility, ProjectOptions, Region, RevolveSpec, ScrewSpec, ShellSpec, SlabSpec,
    SplitTool, SweepControl, SweepLaw, SweepSpec, Tessellation, ThickenSpec, ViewFrame,
};
use nalgebra::{Matrix3, Point2, Point3, Unit, Vector3};

/// netrondev/cadrs brep-conformance-3.0.2 at e433dce3, the `cadrs_kernel` rev in Cargo.toml.
const VERSION: &str = "0.2.13-beta+e433dce3";

/// The contract's linear tolerance ε, mm: a point names the edge or face within `10·ε` of it.
const EPS: f64 = 1e-7;

/// A handle: one of the kernel's bodies, or the empty solid, which the kernel reports as an
/// empty result rather than a body.
#[derive(Clone, Copy, Debug)]
pub enum Solid {
    Empty,
    Body(BodyId),
}

/// The kernel's session: it owns the bodies, and its operations never change their inputs.
pub struct Cadrs(DefaultKernel);

impl Default for Cadrs {
    fn default() -> Self {
        Cadrs(DefaultKernel::new())
    }
}

impl Cadrs {
    /// Runs `f` on the session.
    pub fn with<T>(&mut self, f: impl FnOnce(&mut DefaultKernel) -> T) -> T {
        // The runner silences panics while it runs; `CADRS_PANICS=1` prints each with its
        // backtrace, the hook set at the first call so that it replaces the runner's.
        static TRACE: std::sync::Once = std::sync::Once::new();
        TRACE.call_once(|| {
            if std::env::var_os("CADRS_PANICS").is_some() {
                std::panic::set_hook(Box::new(|info| {
                    let trace = std::backtrace::Backtrace::force_capture();
                    eprintln!("{info}\n{trace}");
                }));
            }
        });
        f(&mut self.0)
    }
}

/// The kernel's error as the protocol's refusal, its kind the kernel's own.
fn refusal(e: KernelError) -> Refusal {
    let reason = e.message();
    match e {
        KernelError::Unsupported(_) => Refusal::unsupported(reason),
        KernelError::InvalidProfile(_)
        | KernelError::InvalidParameter(_)
        | KernelError::InvalidInput(_) => Refusal::invalid(reason),
        _ => Refusal::failed(reason),
    }
}

/// An operation's result as a handle: the kernel's one body, or the empty solid where the kernel
/// says the result is empty.
fn solid(r: Result<OpResult, KernelError>) -> Result<Solid, Refusal> {
    match r {
        Err(KernelError::EmptyResult(_)) => Ok(Solid::Empty),
        Err(e) => Err(refusal(e)),
        Ok(r) => match r.bodies[..] {
            [] => Ok(Solid::Empty),
            [b] => Ok(Solid::Body(b)),
            ref many => Err(Refusal::failed(format!(
                "the kernel gave {} bodies for one solid",
                many.len()
            ))),
        },
    }
}

fn p3(a: model::Vec3) -> Point3<f64> {
    Point3::new(a[0], a[1], a[2])
}

fn v3(a: model::Vec3) -> Vector3<f64> {
    Vector3::new(a[0], a[1], a[2])
}

fn unit(a: model::Vec3) -> Result<Unit<Vector3<f64>>, Refusal> {
    Unit::try_new(v3(a), 0.0).ok_or_else(|| Refusal::invalid(format!("{a:?} has no direction")))
}

fn arr(p: Point3<f64>) -> model::Vec3 {
    [p.x, p.y, p.z]
}

fn pt2(a: [f64; 2]) -> Point2<f64> {
    Point2::new(a[0], a[1])
}

/// The sketch plane of the frame's xy, its x the frame's.
fn xy(f: &model::Frame) -> Result<Plane, Refusal> {
    Ok(Plane {
        origin: p3(f.origin),
        x_dir: unit(f.x)?,
        normal: unit(f.z)?,
    })
}

/// The product of two polynomials in Bernstein form.
fn bernstein_product(p: &[f64], q: &[f64]) -> Vec<f64> {
    let choose = |n: usize, k: usize| -> f64 {
        (0..k).fold(1.0, |c, i| c * (n - i) as f64 / (i + 1) as f64)
    };
    let (dp, dq) = (p.len() - 1, q.len() - 1);
    (0..=dp + dq)
        .map(|k| {
            let mut c = 0.0;
            for i in k.saturating_sub(dq)..=k.min(dp) {
                c += choose(dp, i) * choose(dq, k - i) * p[i] * q[k - i];
            }
            c / choose(dp + dq, k)
        })
        .collect()
}

/// The suite's G^n blend section exactly, as the rational spline it is. With `m` the order plus
/// one, its legs' weights are `α = (1 − w)·t̄^(m+1) / (D·(1 − w + wt))` and
/// `β = (1 − w)·t^(m+1) / (D·(1 − wt))`, `D = t̄^m + t^m`. Over the common denominator
/// `W = D·(1 − w + wt)·(1 − wt)` the point is a polynomial of degree `m + 2` over `W`: a rational
/// Bézier curve. Its weights, `W`'s Bernstein coefficients, are positive or zero for `w < 1` (zero
/// inside where `m > 3`); cut at its middle, each half's are positive. So two pieces of one
/// spline, its knot at ½ (the suite's parameter throughout).
fn gn_section(
    a: [f64; 2],
    apex: [f64; 2],
    b: [f64; 2],
    order: u32,
    w: f64,
) -> Result<Curve2, Refusal> {
    if !(w < 1.0) || !w.is_finite() || order == 0 {
        return Err(Refusal::unsupported(
            "a blend section with thumbweight of 1 or more: the kernel's splines take positive weights",
        ));
    }
    let m = order as usize + 1;
    let mut d = vec![0.0; m + 1];
    (d[0], d[m]) = (1.0, 1.0);
    let (d1, d2) = ([1.0 - w, 1.0], [1.0, 1.0 - w]);
    let weight = bernstein_product(&bernstein_product(&d, &d1), &d2);
    let mut lead = vec![0.0; m + 2];
    lead[0] = 1.0 - w;
    let mut trail = vec![0.0; m + 2];
    trail[m + 1] = 1.0 - w;
    let (la, lb) = (
        bernstein_product(&lead, &d2),
        bernstein_product(&trail, &d1),
    );
    // Homogeneous points (x·W, y·W, W).
    let hom: Vec<[f64; 3]> = (0..weight.len())
        .map(|k| {
            let at = |c: usize| {
                apex[c] * weight[k] + la[k] * (a[c] - apex[c]) + lb[k] * (b[c] - apex[c])
            };
            [at(0), at(1), weight[k]]
        })
        .collect();
    // de Casteljau at ½: the left half's points down the left side, the right's up the right.
    let p = hom.len() - 1;
    let mut rows = hom.clone();
    let (mut left, mut right) = (vec![rows[0]], vec![rows[p]]);
    for r in 1..=p {
        rows = rows
            .windows(2)
            .map(|x| [0, 1, 2].map(|c| 0.5 * (x[0][c] + x[1][c])))
            .collect();
        left.push(rows[0]);
        right.push(rows[rows.len() - 1]);
        let _ = r;
    }
    right.reverse();
    let all: Vec<[f64; 3]> = left.iter().chain(&right[1..]).copied().collect();
    let mut poles: Vec<Point2<f64>> = all
        .iter()
        .map(|h| Point2::new(h[0] / h[2], h[1] / h[2]))
        .collect();
    let weights: Vec<f64> = all.iter().map(|h| h[2]).collect();
    if weights.iter().any(|x| !(*x > 0.0)) {
        return Err(Refusal::unsupported(
            "a blend section whose spline has a weight that is not positive",
        ));
    }
    // (Its ends exactly the legs' ends.)
    let n = poles.len();
    (poles[0], poles[n - 1]) = (pt2(a), pt2(b));
    let mut knots = vec![0.0; p + 1];
    knots.extend(std::iter::repeat_n(0.5, p));
    knots.extend(std::iter::repeat_n(1.0, p + 1));
    Ok(Curve2::Spline {
        degree: p,
        knots,
        poles,
        weights,
        source: None,
    })
}

/// One of the suite's segments as the kernel's curve.
fn curve(s: &profile::Seg) -> Result<Curve2, Refusal> {
    Ok(match *s {
        profile::Seg::Line { a, b } => Curve2::Line {
            a: pt2(a),
            b: pt2(b),
            source: None,
        },
        profile::Seg::Arc {
            center,
            radius,
            sweep,
            ..
        } if sweep.abs() >= TAU => Curve2::Circle {
            center: pt2(center),
            radius: if sweep > 0.0 { radius } else { -radius },
            source: None,
        },
        profile::Seg::Arc {
            center,
            radius,
            start,
            sweep,
        } => Curve2::Arc {
            center: pt2(center),
            radius,
            start_angle: start,
            sweep,
            source: None,
        },
        // The same B-spline: the kernel's spline runs over the same knots' domain, a periodic one
        // closed by its repeated poles.
        profile::Seg::Spline(ref sp) => Curve2::Spline {
            degree: sp.degree,
            knots: sp.knots.clone(),
            poles: sp.ctrl.iter().map(|&c| pt2(c)).collect(),
            weights: Vec::new(),
            source: None,
        },
        // The conic is the rational quadratic Bézier on `a`, `apex`, `b` with weights 1, w, 1.
        profile::Seg::Conic { a, apex, b, w } => Curve2::Spline {
            degree: 2,
            knots: vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            poles: vec![pt2(a), pt2(apex), pt2(b)],
            weights: vec![1.0, w, 1.0],
            source: None,
        },
        profile::Seg::Gn {
            a,
            apex,
            b,
            order,
            w,
        } => gn_section(a, apex, b, order, w)?,
        _ => {
            return Err(Refusal::unsupported(
                "a profile segment newer than this adapter: the kernel has no such curve here",
            ));
        }
    })
}

/// The suite's profile on `plane` as the kernel's: one region, the first loop its outline and the
/// rest its holes.
fn sketch(plane: Plane, p: &profile::Profile) -> Result<Profile, Refusal> {
    // The loops come in any order: the outer one is the one bounding the most area, the rest its
    // holes (a loft's sections list the hole first in every other section).
    let enclosed = |l: &Vec<profile::Seg>| {
        profile::Profile {
            loops: vec![l.clone()],
        }
        .area()
        .abs()
    };
    let first = (0..p.loops.len())
        .max_by(|&i, &j| enclosed(&p.loops[i]).total_cmp(&enclosed(&p.loops[j])))
        .ok_or_else(|| Refusal::invalid("a profile with no loop"))?;
    let mut loops = std::iter::once(&p.loops[first])
        .chain(p.loops.iter().enumerate().filter(|(i, _)| *i != first).map(|(_, l)| l))
        .map(|l| {
            Ok(Loop {
                curves: l.iter().map(curve).collect::<Result<_, Refusal>>()?,
            })
        });
    let outer = loops
        .next()
        .ok_or_else(|| Refusal::invalid("a profile with no loop"))??;
    let holes = loops.collect::<Result<_, Refusal>>()?;
    Ok(Profile::new(
        plane,
        vec![Region {
            outer,
            holes,
            source: None,
        }],
    ))
}

/// Where the point is on the body's boundary, by the kernel's distance query, within `10·ε`.
fn locate(k: &DefaultKernel, b: BodyId, p: model::Vec3) -> Result<DistanceLocation, Refusal> {
    let r = k
        .min_distance(&DistanceTarget::Point(p3(p)), &DistanceTarget::Body(b))
        .map_err(refusal)?;
    if r.distance > 10.0 * EPS {
        return Err(Refusal::invalid(format!(
            "{p:?} is {:e} from the solid's boundary",
            r.distance
        )));
    }
    Ok(r.b_at)
}

/// The edge each point lies on: the nearest edge by the kernel's distance query, within `10·ε` of
/// it. A seam, where a closed face meets itself, is not an edge of the solid. Where the solid
/// touches itself along an edge, cadrs may keep that edge as several edges running one along
/// another; they are one edge of the solid, so the adapter passes the nearest and cadrs answers.
fn edges_at(k: &DefaultKernel, b: BodyId, points: &[model::Vec3]) -> Result<Vec<EdgeId>, Refusal> {
    let edges: Vec<EdgeId> = k
        .edges(b)
        .map_err(refusal)?
        .into_iter()
        .filter(|e| !(e.faces[0].is_some() && e.faces[0] == e.faces[1]))
        .map(|e| e.id)
        .collect();
    points
        .iter()
        .map(|&p| {
            let mut nearest: Option<(EdgeId, f64)> = None;
            for &e in &edges {
                let r = k
                    .min_distance(&DistanceTarget::Point(p3(p)), &DistanceTarget::Edge(b, e))
                    .map_err(refusal)?;
                if r.distance <= 10.0 * EPS && nearest.is_none_or(|(_, d)| r.distance < d) {
                    nearest = Some((e, r.distance));
                }
            }
            nearest
                .map(|(e, _)| e)
                .ok_or_else(|| Refusal::invalid(format!("no edge passes through {p:?}")))
        })
        .collect()
}

/// The face each point lies on. A point on an edge or a vertex is on several faces, and the
/// kernel answers for one: the adapter does not choose. A seam, where a closed face meets itself,
/// is not an edge of the solid: a point there lies on that one face.
fn faces_at(k: &DefaultKernel, b: BodyId, points: &[model::Vec3]) -> Result<Vec<FaceId>, Refusal> {
    points.iter().map(|&p| face_at(k, b, p)).collect()
}

fn face_at(k: &DefaultKernel, b: BodyId, p: model::Vec3) -> Result<FaceId, Refusal> {
    match locate(k, b, p)? {
        DistanceLocation::Face(f, ..) => Ok(f),
        DistanceLocation::Edge(e, _)
            if let Some(f) = k
                .edges(b)
                .map_err(refusal)?
                .into_iter()
                .find(|i| i.id == e)
                .and_then(|i| (i.faces[0] == i.faces[1]).then_some(i.faces[0]).flatten()) =>
        {
            Ok(f)
        }
        _ => Err(Refusal::unsupported(format!(
            "{p:?} lies on an edge: the kernel names one face there"
        ))),
    }
}

/// A fillet whose ball rides a rim where a face beside its edge is narrower than it: the
/// contract's rolling ball ([`FilletSpec::ride_rims`]).
fn rolling(spec: FilletSpec) -> FilletSpec {
    FilletSpec {
        ride_rims: true,
        ..spec
    }
}

fn body(s: &Solid) -> Result<BodyId, Refusal> {
    match *s {
        Solid::Body(b) => Ok(b),
        Solid::Empty => Err(Refusal::invalid("the solid is empty")),
    }
}

/// The matrix and translation of the rows `[M | t]`.
fn rows(m: [[f64; 4]; 3]) -> (Matrix3<f64>, Vector3<f64>) {
    (
        Matrix3::from_fn(|i, j| m[i][j]),
        Vector3::new(m[0][3], m[1][3], m[2][3]),
    )
}

/// The functions the adapter answers, each with one call of cadrs: all of the protocol's.
const SUPPORTS: [&str; 62] = [
    "box",
    "cylinder",
    "sphere",
    "torus",
    "cone",
    "extrude",
    "revolve",
    "screw",
    "loft",
    "loft_through",
    "sweep",
    "sweep_path",
    "slab",
    "union",
    "intersection",
    "difference",
    "union_all",
    "difference_all",
    "fillet",
    "fillet_radii",
    "fillet_variable",
    "fillet_conic",
    "fillet_g2",
    "fillet_setback",
    "fillet_setback_g2",
    "fillet_faces",
    "full_round",
    "chamfer",
    "chamfer_two",
    "chamfer_distances",
    "offset",
    "offset_faces",
    "delete_faces",
    "move_faces",
    "thicken",
    "shell",
    "draft",
    "write_step",
    "sew",
    "read_step",
    "volume",
    "area",
    "classify",
    "closest",
    "normal",
    "curvature",
    "check",
    "centroid",
    "inertia",
    "distance",
    "interference",
    "betti",
    "section_area",
    "section",
    "project",
    "bounding_box",
    "split",
    "mesh",
    "display",
    "raycast",
    "transform",
    "affine",
];

impl Kernel for Cadrs {
    type Solid = Solid;

    fn name(&self) -> String {
        "cadrs".into()
    }

    fn version(&self) -> String {
        VERSION.into()
    }

    fn tolerance(&self) -> f64 {
        tol::POINT
    }

    fn configuration(&self) -> String {
        "chamfers do not run on past their faces (ChamferOpts::overflow false); meshes bound the sag alone (Tessellation::angle π)".into()
    }

    fn reset(&mut self) {
        self.0 = DefaultKernel::new();
    }

    fn supports(&self) -> Vec<String> {
        SUPPORTS.map(String::from).to_vec()
    }

    fn make(&mut self, p: &Primitive) -> Result<Solid, Refusal> {
        use cadrs_kernel::Primitive as K;
        let f = p.frame();
        let (o, z) = (p3(f.origin), unit(f.z)?);
        self.with(|k| match *p {
            Primitive::Box { size, .. } => {
                let world = f.x == [1.0, 0.0, 0.0] && f.y == [0.0, 1.0, 0.0];
                let lo = if world { o } else { Point3::origin() };
                let made = solid(k.primitive(&K::Box {
                    min: lo,
                    max: lo + v3(size),
                }))?;
                if world {
                    return Ok(made);
                }
                // The kernel's box is square to the axes: built at the origin, then placed.
                let b = body(&made)?;
                let r = Matrix3::from_columns(&[v3(f.x), v3(f.y), v3(f.z)]);
                let placed = solid(k.transform_affine(b, r, o.coords));
                k.release(b);
                placed
            }
            Primitive::Cylinder { radius, height, .. } => solid(k.primitive(&K::Cylinder {
                base: o,
                axis: z,
                radius,
                height,
            })),
            Primitive::Sphere { radius, .. } => solid(k.primitive(&K::Sphere {
                center: o,
                radius,
                axis: z,
                seam: unit(f.x)?,
            })),
            // (A tube wider than its ring crosses the axis: the contract refuses it.)
            Primitive::Torus { major, minor, .. } => solid(k.primitive(&K::Torus {
                center: o,
                axis: z,
                major,
                minor,
                spindle: cadrs_kernel::Spindle::Refuse,
            })),
            Primitive::Cone {
                bottom,
                top,
                height,
                ..
            } => solid(k.primitive(&K::Cone {
                base: o,
                axis: z,
                base_radius: bottom,
                top_radius: top,
                height,
            })),
            Primitive::Extrude {
                ref profile,
                height,
                ..
            } => solid(k.extrude(&sketch(xy(&f)?, profile)?, Extent::Blind(height))),
            Primitive::Revolve {
                ref profile, angle, ..
            } => {
                // Drawn with x out from the axis and y along it: the plane of the frame's x and z.
                let plane = Plane {
                    origin: o,
                    x_dir: unit(f.x)?,
                    normal: unit([-f.y[0], -f.y[1], -f.y[2]])?,
                };
                let axis = Axis { origin: o, dir: z };
                let whole = angle.abs() >= TAU;
                let spec = RevolveSpec::solid(axis, (!whole).then_some(angle));
                solid(k.revolve_with(&sketch(plane, profile)?, &spec))
            }
            Primitive::Sweep {
                ref profile,
                ref path,
                ..
            } => {
                // The path in the plane of the frame's z (its start, 2D x) and x (where its bends
                // turn, 2D y).
                let plane = Plane {
                    origin: o,
                    x_dir: z,
                    normal: unit(f.y)?,
                };
                let (mut at, mut heading) = (Point2::origin(), 0.0_f64);
                let mut curves = Vec::new();
                for seg in path {
                    let dir = nalgebra::Vector2::new(heading.cos(), heading.sin());
                    let curve = match *seg {
                        model::PathSeg::Line { length } => {
                            let end = at + dir * length;
                            let c = Curve2::Line {
                                a: at,
                                b: end,
                                source: None,
                            };
                            at = end;
                            c
                        }
                        model::PathSeg::Arc { radius, angle } => {
                            let left = nalgebra::Vector2::new(-dir.y, dir.x);
                            let center = at + left * radius * angle.signum();
                            let start = (at - center).y.atan2((at - center).x);
                            let end = start + angle;
                            let c = Curve2::Arc {
                                center,
                                radius,
                                start_angle: start,
                                sweep: angle,
                                source: None,
                            };
                            at = center + nalgebra::Vector2::new(end.cos(), end.sin()) * radius;
                            heading += angle;
                            c
                        }
                    };
                    curves.push(PathCurve::Sketch { plane, curve });
                }
                let spec = SweepSpec {
                    body: BodyKind::Solid,
                    path: curves,
                    control: SweepControl::None,
                    faces: Vec::new(),
                    corners: Default::default(),
                };
                solid(k.sweep_with(&sketch(xy(&f)?, profile)?, &spec))
            }
            Primitive::SweepPath {
                ref profile,
                ref path,
                twist,
                ..
            } => {
                let world = |c: [f64; 3]| o + v3(f.x) * c[0] + v3(f.y) * c[1] + v3(f.z) * c[2];
                let spec = SweepSpec {
                    body: BodyKind::Solid,
                    path: vec![PathCurve::Bspline(Bspline3 {
                        degree: path.degree,
                        knots: path.knots.clone(),
                        poles: path.ctrl.iter().map(|&c| world(c)).collect(),
                        weights: Vec::new(),
                    })],
                    control: SweepControl::None,
                    faces: Vec::new(),
                    corners: Default::default(),
                };
                let law = SweepLaw {
                    twist,
                    scale: 1.0,
                    spiral: false,
                };
                solid(k.sweep_with_law(&sketch(xy(&f)?, profile)?, &spec, &law))
            }
            Primitive::Loft {
                ref profile,
                scale,
                height,
                ..
            } => {
                // The top section is the protocol crate's scaled copy, the same for every adapter.
                let mut top = xy(&f)?;
                top.origin += z.into_inner() * height;
                let spec = LoftSpec {
                    body: BodyKind::Solid,
                    sections: vec![
                        LoftSection::Profile(sketch(xy(&f)?, profile)?),
                        LoftSection::Profile(sketch(top, &profile.scaled(scale))?),
                    ],
                    start: LoftEnd::default(),
                    end: LoftEnd::default(),
                    source: 0,
                };
                solid(k.loft_with(&spec))
            }
            Primitive::Screw {
                ref profile,
                rise,
                angle,
                ..
            } => {
                // Drawn as for revolve: x out from the axis and y along it.
                let plane = Plane {
                    origin: o,
                    x_dir: unit(f.x)?,
                    normal: unit([-f.y[0], -f.y[1], -f.y[2]])?,
                };
                let spec = ScrewSpec {
                    axis: Axis { origin: o, dir: z },
                    rise,
                    angle,
                };
                solid(k.screw(&sketch(plane, profile)?, &spec))
            }
            Primitive::Slab {
                size,
                ref knots_u,
                ref knots_v,
                ref heights,
                ..
            } => solid(k.slab(&SlabSpec {
                origin: o,
                x: unit(f.x)?,
                y: unit(f.y)?,
                size,
                knots_u: knots_u.clone(),
                knots_v: knots_v.clone(),
                heights: heights.clone(),
            })),
        })
    }

    fn loft_through(
        &mut self,
        frame: &model::Frame,
        profiles: &[profile::Profile],
        heights: &[f64],
    ) -> Result<Solid, Refusal> {
        if profiles.len() != heights.len() {
            return Err(Refusal::invalid(format!(
                "{} profiles at {} heights",
                profiles.len(),
                heights.len()
            )));
        }
        let sections = profiles
            .iter()
            .zip(heights)
            .map(|(p, &h)| {
                let mut plane = xy(frame)?;
                plane.origin += v3(frame.z) * h;
                Ok(LoftSection::Profile(sketch(plane, p)?))
            })
            .collect::<Result<_, Refusal>>()?;
        let spec = LoftSpec {
            body: BodyKind::Solid,
            sections,
            start: LoftEnd::default(),
            end: LoftEnd::default(),
            source: 0,
        };
        self.with(|k| solid(k.loft_with(&spec)))
    }

    fn union(&mut self, a: &Solid, b: &Solid) -> Result<Solid, Refusal> {
        match (*a, *b) {
            (Solid::Empty, other) | (other, Solid::Empty) => Ok(other),
            (Solid::Body(a), Solid::Body(b)) => {
                self.with(|k| solid(k.boolean(BoolOp::Union, a, &[b])))
            }
        }
    }

    fn intersection(&mut self, a: &Solid, b: &Solid) -> Result<Solid, Refusal> {
        match (*a, *b) {
            (Solid::Body(a), Solid::Body(b)) => {
                self.with(|k| solid(k.boolean(BoolOp::Intersect, a, &[b])))
            }
            _ => Ok(Solid::Empty),
        }
    }

    fn difference(&mut self, a: &Solid, b: &Solid) -> Result<Solid, Refusal> {
        match (*a, *b) {
            (Solid::Empty, _) => Ok(Solid::Empty),
            (a, Solid::Empty) => Ok(a),
            (Solid::Body(a), Solid::Body(b)) => {
                self.with(|k| solid(k.boolean(BoolOp::Subtract, a, &[b])))
            }
        }
    }

    fn union_all(&mut self, solids: &[&Solid]) -> Result<Solid, Refusal> {
        let bodies: Vec<BodyId> = solids.iter().filter_map(|s| body(s).ok()).collect();
        match bodies[..] {
            [] => Ok(Solid::Empty),
            [one] => Ok(Solid::Body(one)),
            [first, ref rest @ ..] => self.with(|k| solid(k.boolean(BoolOp::Union, first, rest))),
        }
    }

    fn difference_all(&mut self, target: &Solid, tools: &[&Solid]) -> Result<Solid, Refusal> {
        let Solid::Body(target) = *target else {
            return Ok(Solid::Empty);
        };
        let tools: Vec<BodyId> = tools.iter().filter_map(|s| body(s).ok()).collect();
        if tools.is_empty() {
            return Ok(Solid::Body(target));
        }
        self.with(|k| solid(k.boolean(BoolOp::Subtract, target, &tools)))
    }

    fn volume(&mut self, s: &Solid) -> Result<f64, Refusal> {
        match *s {
            Solid::Empty => Ok(0.0),
            Solid::Body(b) => {
                self.with(|k| k.mass_properties(b).map(|m| m.volume).map_err(refusal))
            }
        }
    }

    fn area(&mut self, s: &Solid) -> Result<f64, Refusal> {
        match *s {
            Solid::Empty => Ok(0.0),
            Solid::Body(b) => self.with(|k| {
                k.mass_properties(b)
                    .map(|m| m.surface_area)
                    .map_err(refusal)
            }),
        }
    }

    fn check(&mut self, s: &Solid) -> Result<Vec<String>, Refusal> {
        match *s {
            Solid::Empty => Ok(Vec::new()),
            Solid::Body(b) => self.with(|k| Ok(k.get(b).map_err(refusal)?.check())),
        }
    }

    fn classify(&mut self, s: &Solid, points: &[model::Vec3]) -> Result<Vec<model::Side>, Refusal> {
        let Solid::Body(b) = *s else {
            return Ok(vec![model::Side::Out; points.len()]);
        };
        let pts: Vec<Point3<f64>> = points.iter().map(|&p| p3(p)).collect();
        self.with(|k| {
            let sides = k.classify_many(b, &pts, EPS).map_err(refusal)?;
            Ok(sides
                .into_iter()
                .map(|c| match c {
                    PointClass::Inside => model::Side::In,
                    PointClass::OnBoundary => model::Side::On,
                    PointClass::Outside => model::Side::Out,
                })
                .collect())
        })
    }

    fn closest(&mut self, s: &Solid, points: &[model::Vec3]) -> Result<Vec<model::Vec3>, Refusal> {
        let b = body(s)?;
        self.with(|k| {
            points
                .iter()
                .map(|&p| {
                    k.min_distance(&DistanceTarget::Point(p3(p)), &DistanceTarget::Solid(b))
                        .map(|r| arr(r.b))
                        .map_err(refusal)
                })
                .collect()
        })
    }

    fn normal(
        &mut self,
        s: &Solid,
        points: &[model::Vec3],
    ) -> Result<Vec<Option<model::Vec3>>, Refusal> {
        let Solid::Body(b) = *s else {
            return Ok(vec![None; points.len()]);
        };
        let pts: Vec<Point3<f64>> = points.iter().map(|&p| p3(p)).collect();
        self.with(|k| {
            let n = k.boundary_normals(b, &pts, 10.0 * EPS).map_err(refusal)?;
            Ok(n.into_iter().map(|n| n.map(|n| [n.x, n.y, n.z])).collect())
        })
    }

    fn fillet(&mut self, s: &Solid, edges: &[model::Vec3], radius: f64) -> Result<Solid, Refusal> {
        let b = body(s)?;
        self.with(|k| {
            let ids = edges_at(k, b, edges)?;
            // (A ball rides a rim past a face narrower than the round, as the contract's rolling
            // ball does.)
            solid(k.fillet_with(b, &ids, &rolling(FilletSpec::radius(radius))))
        })
    }

    fn fillet_conic(
        &mut self,
        s: &Solid,
        edges: &[model::Vec3],
        setback: f64,
        rho: f64,
    ) -> Result<Solid, Refusal> {
        let b = body(s)?;
        let spec = FilletSpec {
            size: FilletSize::Setback(setback),
            allow_overflow: true,
            profile: FilletProfile::Conic { rho },
            propagate: true,
            ride_rims: true,
        };
        self.with(|k| {
            let ids = edges_at(k, b, edges)?;
            solid(k.fillet_with(b, &ids, &spec))
        })
    }

    fn fillet_g2(
        &mut self,
        s: &Solid,
        edges: &[model::Vec3],
        offset: f64,
        center: f64,
    ) -> Result<Solid, Refusal> {
        let b = body(s)?;
        let spec = FilletSpec {
            size: FilletSize::Radius(offset),
            allow_overflow: true,
            profile: FilletProfile::Thumbweight {
                center: Some(center),
            },
            propagate: true,
            ride_rims: true,
        };
        self.with(|k| {
            let ids = edges_at(k, b, edges)?;
            solid(k.fillet_with(b, &ids, &spec))
        })
    }

    fn fillet_setback(
        &mut self,
        s: &Solid,
        edges: &[model::Vec3],
        radius: f64,
        setback: f64,
    ) -> Result<Solid, Refusal> {
        let b = body(s)?;
        self.with(|k| {
            let ids = edges_at(k, b, edges)?;
            solid(k.fillet_setback(b, &ids, &rolling(FilletSpec::radius(radius)), setback))
        })
    }

    fn fillet_setback_g2(
        &mut self,
        s: &Solid,
        edges: &[model::Vec3],
        radius: f64,
        setback: f64,
    ) -> Result<Solid, Refusal> {
        let b = body(s)?;
        let spec = FilletSpec {
            profile: FilletProfile::Thumbweight { center: None },
            ..rolling(FilletSpec::radius(radius))
        };
        self.with(|k| {
            let ids = edges_at(k, b, edges)?;
            solid(k.fillet_setback(b, &ids, &spec, setback))
        })
    }

    fn fillet_faces(
        &mut self,
        s: &Solid,
        face_a: model::Vec3,
        face_b: model::Vec3,
        radius: f64,
    ) -> Result<Solid, Refusal> {
        let b = body(s)?;
        self.with(|k| {
            let (fa, fb) = (face_at(k, b, face_a)?, face_at(k, b, face_b)?);
            solid(k.fillet_faces(b, fa, fb, radius))
        })
    }

    fn fillet_radii(
        &mut self,
        s: &Solid,
        edges: &[model::Vec3],
        radii: &[f64],
    ) -> Result<Solid, Refusal> {
        if edges.len() != radii.len() {
            return Err(Refusal::invalid(format!(
                "{} edges but {} radii",
                edges.len(),
                radii.len()
            )));
        }
        let b = body(s)?;
        self.with(|k| {
            // Each point's chain at its radius (an edge split for nothing, as at a sphere's
            // seam, is one edge of the chain), the first point's radius for an edge two chains
            // share.
            let mut laws: Vec<FilletLaw> = Vec::new();
            for (edge, &r) in edges_at(k, b, edges)?.into_iter().zip(radii) {
                for e in k.tangent_chain(b, edge).map_err(refusal)? {
                    if !laws.iter().any(|l| l.edge == e) {
                        laws.push(FilletLaw::linear(e, vec![(0.0, r), (1.0, r)]));
                    }
                }
            }
            solid(k.fillet_variable(b, &laws, true))
        })
    }

    fn fillet_variable(
        &mut self,
        s: &Solid,
        edge: model::Vec3,
        from: model::Vec3,
        r_from: f64,
        r_to: f64,
    ) -> Result<Solid, Refusal> {
        let b = body(s)?;
        self.with(|k| {
            let e = edges_at(k, b, &[edge])?[0];
            let info = k
                .edges(b)
                .map_err(refusal)?
                .into_iter()
                .find(|i| i.id == e)
                .ok_or_else(|| Refusal::failed("the kernel lost the edge it named"))?;
            // The law runs from the edge's start: `from` names one of its ends.
            let at_start = (info.start - p3(from)).norm() <= (info.end - p3(from)).norm();
            let radii = if at_start {
                vec![(0.0, r_from), (1.0, r_to)]
            } else {
                vec![(0.0, r_to), (1.0, r_from)]
            };
            // (The contract's radius changes evenly with length along the edge.)
            let law = FilletLaw::linear(e, radii).along_length();
            solid(k.fillet_variable(b, &[law], true))
        })
    }

    fn full_round(
        &mut self,
        s: &Solid,
        side_a: model::Vec3,
        middle: model::Vec3,
        side_b: model::Vec3,
    ) -> Result<Solid, Refusal> {
        let b = body(s)?;
        self.with(|k| {
            let (a, m, c) = (
                face_at(k, b, side_a)?,
                face_at(k, b, middle)?,
                face_at(k, b, side_b)?,
            );
            solid(k.full_round(b, a, m, c))
        })
    }

    fn chamfer(
        &mut self,
        s: &Solid,
        edges: &[model::Vec3],
        distance: f64,
    ) -> Result<Solid, Refusal> {
        let b = body(s)?;
        self.with(|k| {
            let ids = edges_at(k, b, edges)?;
            let opts = ChamferOpts {
                overflow: false,
                propagate: true,
                // (The contract's distances are straight from the edge.)
                measurement: ChamferMeasure::Straight,
                ..ChamferOpts::new(ChamferSpec::EqualDistance(distance))
            };
            solid(k.chamfer_with(b, &ids, &opts))
        })
    }

    fn chamfer_distances(
        &mut self,
        s: &Solid,
        edges: &[model::Vec3],
        distances: &[f64],
    ) -> Result<Solid, Refusal> {
        let b = body(s)?;
        self.with(|k| {
            let ids = edges_at(k, b, edges)?;
            solid(k.chamfer_distances(b, &ids, distances, false))
        })
    }

    fn chamfer_two(
        &mut self,
        s: &Solid,
        edge: model::Vec3,
        face: model::Vec3,
        d1: f64,
        d2: f64,
    ) -> Result<Solid, Refusal> {
        let b = body(s)?;
        self.with(|k| {
            let e = edges_at(k, b, &[edge])?;
            let f = face_at(k, b, face)?;
            let opts = ChamferOpts {
                overflow: false,
                propagate: true,
                measurement: ChamferMeasure::Straight,
                ..ChamferOpts::new(ChamferSpec::TwoDistances(d1, d2)).first_on(f)
            };
            solid(k.chamfer_with(b, &e, &opts))
        })
    }

    fn offset(&mut self, s: &Solid, distance: f64) -> Result<Solid, Refusal> {
        let b = body(s)?;
        let spec = OffsetSpec {
            distance,
            faces: Vec::new(),
            sharp: false,
        };
        self.with(|k| solid(k.offset(b, &spec)))
    }

    fn offset_faces(
        &mut self,
        s: &Solid,
        faces: &[model::Vec3],
        distance: f64,
    ) -> Result<Solid, Refusal> {
        let b = body(s)?;
        self.with(|k| {
            let spec = OffsetSpec {
                distance: 0.0,
                faces: faces_at(k, b, faces)?
                    .into_iter()
                    .map(|f| (f, distance))
                    .collect(),
                sharp: true,
            };
            solid(k.offset(b, &spec))
        })
    }

    fn delete_faces(&mut self, s: &Solid, faces: &[model::Vec3]) -> Result<Solid, Refusal> {
        let b = body(s)?;
        self.with(|k| {
            let ids = faces_at(k, b, faces)?;
            solid(k.delete_faces(b, &ids))
        })
    }

    fn move_faces(
        &mut self,
        s: &Solid,
        faces: &[model::Vec3],
        matrix: [[f64; 4]; 3],
    ) -> Result<Solid, Refusal> {
        let b = body(s)?;
        let (linear, translation) = rows(matrix);
        self.with(|k| {
            let ids = faces_at(k, b, faces)?;
            solid(k.move_faces(
                b,
                &ids,
                &Motion {
                    linear,
                    translation,
                },
            ))
        })
    }

    fn thicken(
        &mut self,
        s: &Solid,
        faces: &[model::Vec3],
        thickness: f64,
    ) -> Result<Solid, Refusal> {
        let b = body(s)?;
        self.with(|k| {
            let faces = faces_at(k, b, faces)?
                .into_iter()
                .map(|face| FaceInput {
                    body: b,
                    face,
                    source: 0,
                })
                .collect();
            let spec = ThickenSpec {
                bodies: Vec::new(),
                faces,
                profiles: Vec::new(),
                along: thickness.max(0.0),
                against: (-thickness).max(0.0),
                sharp: false,
                source: 0,
            };
            solid(k.thicken_surfaces(&spec))
        })
    }

    fn shell(&mut self, s: &Solid, open: &[model::Vec3], thickness: f64) -> Result<Solid, Refusal> {
        let b = body(s)?;
        self.with(|k| {
            let spec = ShellSpec {
                remove: faces_at(k, b, open)?,
                thickness,
                outward: false,
                hollow: open.is_empty(),
                sharp: false,
                nothing_hollowed: Default::default(),
            };
            solid(k.shell_with(b, &spec))
        })
    }

    fn draft(
        &mut self,
        s: &Solid,
        faces: &[model::Vec3],
        origin: model::Vec3,
        pull: model::Vec3,
        angle: f64,
    ) -> Result<Solid, Refusal> {
        let b = body(s)?;
        let pull = unit(pull)?;
        self.with(|k| {
            let spec = DraftSpec {
                faces: faces_at(k, b, faces)?,
                angle,
                pull,
                neutral: p3(origin),
                neutral_normal: None,
                tangent_propagation: false,
            };
            solid(k.draft(b, &spec))
        })
    }

    fn transform(&mut self, s: &Solid, matrix: [[f64; 4]; 3]) -> Result<Solid, Refusal> {
        self.affine(s, matrix)
    }

    fn affine(&mut self, s: &Solid, matrix: [[f64; 4]; 3]) -> Result<Solid, Refusal> {
        let Solid::Body(b) = *s else {
            return Ok(Solid::Empty);
        };
        let (m, t) = rows(matrix);
        self.with(|k| solid(k.transform_affine(b, m, t)))
    }

    fn raycast(&mut self, s: &Solid, o: model::Vec3, d: model::Vec3) -> Result<Vec<f64>, Refusal> {
        let Solid::Body(b) = *s else {
            return Ok(Vec::new());
        };
        self.with(|k| {
            let hits = k.ray_hits(b, p3(o), v3(d)).map_err(refusal)?;
            // The kernel casts a whole line: the ray is its meetings ahead of the origin.
            Ok(hits.iter().map(|h| h.t).filter(|&t| t >= 0.0).collect())
        })
    }

    fn write_step(&mut self, s: &Solid) -> Result<String, Refusal> {
        let b = body(s)?;
        self.with(|k| {
            let bytes = k.export_step(&[b]).map_err(refusal)?;
            String::from_utf8(bytes).map_err(|e| Refusal::failed(e.to_string()))
        })
    }

    fn read_step(&mut self, text: &str) -> Result<Solid, Refusal> {
        self.with(|k| {
            let bodies = k.import_step(text.as_bytes()).map_err(refusal)?;
            match bodies[..] {
                [] => Ok(Solid::Empty),
                [b] => Ok(Solid::Body(b)),
                // The file's solids, gathered as one set.
                ref many => solid(k.compound(many)),
            }
        })
    }

    fn sew(&mut self, text: &str, tolerance: f64) -> Result<Solid, Refusal> {
        self.with(|k| solid(k.sew_step(text.as_bytes(), tolerance)))
    }

    fn centroid(&mut self, s: &Solid) -> Result<Option<model::Vec3>, Refusal> {
        let Solid::Body(b) = *s else {
            return Ok(None);
        };
        self.with(|k| {
            let m = k.mass_properties(b).map_err(refusal)?;
            Ok(Some(arr(m.center_of_mass)))
        })
    }

    fn inertia(&mut self, s: &Solid) -> Result<[[f64; 3]; 3], Refusal> {
        let Solid::Body(b) = *s else {
            return Ok([[0.0; 3]; 3]);
        };
        self.with(|k| {
            let i = k.mass_properties(b).map_err(refusal)?.inertia;
            Ok([0, 1, 2].map(|r| [0, 1, 2].map(|c| i[(r, c)])))
        })
    }

    fn distance(&mut self, a: &Solid, b: &Solid) -> Result<f64, Refusal> {
        let (a, b) = (body(a)?, body(b)?);
        self.with(|k| {
            k.min_distance(&DistanceTarget::Solid(a), &DistanceTarget::Solid(b))
                .map(|r| r.distance)
                .map_err(refusal)
        })
    }

    fn curvature(
        &mut self,
        s: &Solid,
        points: &[model::Vec3],
    ) -> Result<Vec<Option<[f64; 2]>>, Refusal> {
        let b = body(s)?;
        let pts: Vec<Point3<f64>> = points.iter().map(|&p| p3(p)).collect();
        self.with(|k| k.curvatures_at(b, &pts).map_err(refusal))
    }

    fn section(
        &mut self,
        s: &Solid,
        origin: model::Vec3,
        normal: model::Vec3,
        tolerance: f64,
    ) -> Result<Vec<Vec<model::Vec3>>, Refusal> {
        let Solid::Body(b) = *s else {
            return Ok(Vec::new());
        };
        self.with(|k| {
            let pieces = k
                .plane_section(b, p3(origin), v3(normal), tolerance)
                .map_err(refusal)?;
            Ok(pieces
                .into_iter()
                .map(|p| p.into_iter().map(arr).collect())
                .collect())
        })
    }

    fn section_area(
        &mut self,
        s: &Solid,
        origin: model::Vec3,
        normal: model::Vec3,
    ) -> Result<f64, Refusal> {
        let Solid::Body(b) = *s else {
            return Ok(0.0);
        };
        self.with(|k| k.section_area(b, p3(origin), v3(normal)).map_err(refusal))
    }

    fn betti(&mut self, s: &Solid) -> Result<[u64; 3], Refusal> {
        let Solid::Body(b) = *s else {
            return Ok([0, 0, 0]);
        };
        self.with(|k| k.betti_numbers(b).map_err(refusal))
    }

    fn interference(&mut self, a: &Solid, b: &Solid) -> Result<brep_protocol::Meeting, Refusal> {
        let (a, b) = (body(a)?, body(b)?);
        self.with(|k| {
            let m = k.interference(a, b).map_err(refusal)?;
            Ok(brep_protocol::Meeting {
                volume: m.volume,
                gap: m.gap,
            })
        })
    }

    fn bounding_box(&mut self, s: &Solid) -> Result<[model::Vec3; 2], Refusal> {
        let b = body(s)?;
        self.with(|k| {
            let bb = k.bounding_box(b).map_err(refusal)?;
            Ok([arr(bb.min), arr(bb.max)])
        })
    }

    fn split(
        &mut self,
        s: &Solid,
        origin: model::Vec3,
        normal: model::Vec3,
    ) -> Result<(Solid, Solid), Refusal> {
        let Solid::Body(b) = *s else {
            return Ok((Solid::Empty, Solid::Empty));
        };
        let n = unit(normal)?;
        let o = p3(origin);
        let hint = if n.x.abs() < 0.9 {
            Vector3::x()
        } else {
            Vector3::y()
        };
        let plane = Plane {
            origin: o,
            x_dir: Unit::new_normalize(hint - n.into_inner() * hint.dot(&n)),
            normal: n,
        };
        self.with(|k| {
            let r = k.split(b, &SplitTool::Plane(plane), 0).map_err(refusal)?;
            // Sorted by side: the kernel's result's solids, each by where its centroid lies.
            let (mut ahead, mut behind) = (Vec::new(), Vec::new());
            let mut pieces = Vec::new();
            for body in r.bodies {
                for s in k.split_solids(body).map_err(refusal)? {
                    pieces.extend(s.bodies);
                }
            }
            for piece in pieces {
                let c = k.mass_properties(piece).map_err(refusal)?.center_of_mass;
                if (c - o).dot(&n) > 0.0 {
                    ahead.push(piece);
                } else {
                    behind.push(piece);
                }
            }
            let mut side = |pieces: Vec<BodyId>| match pieces[..] {
                [] => Ok(Solid::Empty),
                [one] => Ok(Solid::Body(one)),
                ref many => solid(k.compound(many)),
            };
            Ok((side(ahead)?, side(behind)?))
        })
    }

    fn mesh(&mut self, s: &Solid, tolerance: f64) -> Result<brep_protocol::Mesh, Refusal> {
        let Solid::Body(b) = *s else {
            return Ok(brep_protocol::Mesh::default());
        };
        self.with(|k| {
            let m = k
                .tessellate(
                    b,
                    Tessellation {
                        deflection: tolerance,
                        // The protocol bounds the sag alone: no angle limit of the kernel's own.
                        angle: std::f64::consts::PI,
                    },
                )
                .map_err(refusal)?;
            Ok(brep_protocol::Mesh::new(
                m.positions.iter().map(|&p| arr(p)).collect(),
                m.indices,
            ))
        })
    }

    fn display(&mut self, s: &Solid, tolerance: f64) -> Result<brep_protocol::Display, Refusal> {
        let Solid::Body(b) = *s else {
            return Ok(brep_protocol::Display::default());
        };
        self.with(|k| {
            let m = k
                .tessellate(
                    b,
                    Tessellation {
                        deflection: tolerance,
                        // The protocol bounds the sag alone: no angle limit of the kernel's own.
                        angle: std::f64::consts::PI,
                    },
                )
                .map_err(refusal)?;
            let info = k.edges(b).map_err(refusal)?;
            // Each face its own vertices, in the order its triangles first use them.
            let mut faces: Vec<(FaceId, brep_protocol::DisplayFace, Vec<Option<u32>>)> = Vec::new();
            for (t, &f) in m.indices.iter().zip(&m.triangle_faces) {
                let i = match faces.iter().position(|(id, ..)| *id == f) {
                    Some(i) => i,
                    None => {
                        faces.push((f, Default::default(), vec![None; m.positions.len()]));
                        faces.len() - 1
                    }
                };
                let (_, face, map) = &mut faces[i];
                let tri = t.map(|v| {
                    *map[v as usize].get_or_insert_with(|| {
                        face.positions.push(arr(m.positions[v as usize]));
                        let n = m.normals[v as usize];
                        face.normals.push([n.x, n.y, n.z]);
                        face.positions.len() as u32 - 1
                    })
                });
                face.triangles.push(tri);
            }
            // Each edge names its faces by their place in `faces`. An edge whose one face meets
            // itself is a seam. cadrs measures no turn between an edge's faces, and does not say
            // where an edge only splits one surface, so neither is given.
            let place = |f: FaceId| faces.iter().position(|(id, ..)| *id == f).map(|i| i as u32);
            let (mut edges, mut seams) = (Vec::new(), Vec::new());
            for (id, line) in &m.edges {
                let points: Vec<model::Vec3> = line.iter().map(|&p| arr(p)).collect();
                let sides = info
                    .iter()
                    .find(|e| e.id == *id)
                    .map_or([None; 2], |e| e.faces);
                if sides[0].is_some() && sides[0] == sides[1] {
                    seams.push(points);
                    continue;
                }
                let named = sides.iter().flatten().filter_map(|&f| place(f)).collect();
                edges.push(brep_protocol::DisplayEdge::new(points, named, None, false));
            }
            Ok(brep_protocol::Display::new(
                faces.into_iter().map(|(_, f, _)| f).collect(),
                edges,
                seams,
            ))
        })
    }

    fn project(
        &mut self,
        s: &Solid,
        direction: model::Vec3,
        tolerance: f64,
    ) -> Result<brep_protocol::Projection, Refusal> {
        let b = body(s)?;
        let (u, _) = brep_protocol::view_axes(direction);
        let frame = ViewFrame::new(v3(direction), v3(u));
        let opts = ProjectOptions {
            tolerance,
            hidden: true,
        };
        self.with(|k| {
            let drawn = k.project(&[b], &frame, &opts).map_err(refusal)?;
            let mut out = brep_protocol::Projection::default();
            for e in drawn.edges {
                let line = e.points.iter().map(|p| [p.x, p.y]).collect();
                match e.visibility {
                    ProjVisibility::Visible => out.visible.push(line),
                    ProjVisibility::Hidden => out.hidden.push(line),
                }
            }
            Ok(out)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_listed_function_is_one_of_the_protocols_once() {
        for f in SUPPORTS {
            assert!(brep_protocol::FUNCTIONS.contains(&f), "{f}");
        }
        let mut sorted = SUPPORTS.to_vec();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), SUPPORTS.len());
    }
}
