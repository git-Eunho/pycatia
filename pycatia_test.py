import logging
from typing import Any

from pycatia import catia
from pycatia.enumeration.enumeration_types import cat_constraint_type, cat_fillet_edge_propagation

logger = logging.getLogger(__name__)


def cst_index(name: str) -> int:
    if name not in cat_constraint_type:
        raise ValueError(f"Constraint type '{name}' not found in cat_constraint_type")
    return cat_constraint_type.index(name)


def ref(part: Any, obj: Any) -> Any:
    if hasattr(part, "create_reference_from_object"):
        try:
            return part.create_reference_from_object(obj)
        except Exception as exc:
            logger.debug("create_reference_from_object failed; falling back to raw object", exc_info=exc)
    return obj


def add_on(constraints: Any, part: Any, a: Any, b: Any) -> bool:
    on_type = cst_index("catCstTypeOn")
    try:
        constraints.add_bi_elt_cst(on_type, ref(part, a), ref(part, b))
        return True
    except Exception as exc:
        logger.debug("add_bi_elt_cst with references failed; retrying with raw objects", exc_info=exc)
        try:
            constraints.add_bi_elt_cst(on_type, a, b)
            return True
        except Exception as exc2:
            logger.debug("add_bi_elt_cst failed", exc_info=exc2)
            return False


def set_dim_value(cst: Any, value_mm: float) -> None:
    if hasattr(cst, "dimension") and hasattr(cst.dimension, "value"):
        cst.dimension.value = value_mm
        return
    if hasattr(cst, "dimension") and hasattr(cst.dimension, "Value"):
        cst.dimension.Value = value_mm
        return
    if hasattr(cst, "value"):
        cst.value = value_mm
        return
    if hasattr(cst, "Value"):
        cst.Value = value_mm
        return
    raise AttributeError("Constraint dimension value setter not found.")


def add_length(constraints: Any, line: Any, value_mm: float) -> bool:
    if "catCstTypeLength" not in cat_constraint_type:
        return False
    try:
        length_type = cst_index("catCstTypeLength")
        cst = constraints.add_mono_elt_cst(length_type, line)
        set_dim_value(cst, value_mm)
        return True
    except Exception as exc:
        logger.debug("add_length failed", exc_info=exc)
        return False


def get_sketch_origin(sketch: Any) -> Any:
    # AbsoluteAxis -> Origin (환경별 속성명 차이 대비)
    if hasattr(sketch, "absolute_axis"):
        ax = sketch.absolute_axis
        for name in ("origin", "Origin", "origin_point", "OriginPoint"):
            if hasattr(ax, name):
                return getattr(ax, name)

    if hasattr(sketch, "AbsoluteAxis"):
        ax = sketch.AbsoluteAxis
        for name in ("origin", "Origin", "origin_point", "OriginPoint"):
            if hasattr(ax, name):
                return getattr(ax, name)

    raise AttributeError("Could not access AbsoluteAxis->Origin on this sketch.")


def _nearly_equal(a: float, b: float, tol: float = 1e-4) -> bool:
    return abs(a - b) <= tol


def _xy_matches(x0: float, y0: float, x: float, y: float, tol: float) -> bool:
    return _nearly_equal(x0, x, tol) and _nearly_equal(y0, y, tol)


def _z_span_matches(z0: float, z1: float, expected: float, tol: float) -> bool:
    zmin, zmax = (z0, z1) if z0 <= z1 else (z1, z0)
    return _nearly_equal(zmin, 0.0, tol) and _nearly_equal(zmax, expected, tol)


def find_vertical_edge_reference_at_xy(doc: Any, part: Any, search_root: Any, x: float, y: float, z1: float) -> Any:
    """Find the vertical solid edge at (x, y) extruded from z=0 to z=z1.

    CATIA 환경에 따라 measurable 좌표가 mm 또는 m 단위 스케일로 반환될 수 있어
    두 경우를 모두 매칭합니다.
    """

    selection = doc.selection
    spa_workbench = doc.spa_workbench()

    queries = [
        "Topology.Edge,in",
        "Topology.Curve,in",
        "Edge,in",
        "Topology.Edge,all",
        "Topology.Curve,all",
        "Edge,all",
        "'Part Design'.Edge,in",
        "'Part Design'.Edge,all",
    ]

    found_any = False
    for q in queries:
        selection.clear()

        if q.endswith(",in"):
            try:
                selection.add(search_root)
            except Exception as exc:
                logger.debug("selection.add(pad) failed; skipping ',in' query", extra={"query": q}, exc_info=exc)
                continue

        try:
            selection.search(q)
            if selection.count > 0:
                found_any = True
                break
        except Exception as exc:
            logger.debug("selection.search failed", extra={"query": q}, exc_info=exc)

    if not found_any:
        selection.clear()
        return None

    # mm 스케일(기본) + m 스케일(1/1000) 둘 다 체크
    targets = [
        (x, y, z1, 1e-2),
        (x / 1000.0, y / 1000.0, z1 / 1000.0, 1e-5),
    ]

    target_ref = None
    for i in range(1, selection.count + 1):
        try:
            selected = selection.item2(i)
            edge_ref = selected.reference
            measurable = spa_workbench.get_measurable(edge_ref)
            coords = measurable.get_points_on_curve()  # (x0,y0,z0,xm,ym,zm,x1,y1,z1)
            x0, y0, z0, _, _, _, x2, y2, z2 = coords

            # 수직 에지는 X/Y가 양 끝점에서 동일
            if not (_nearly_equal(x0, x2, 1e-6) and _nearly_equal(y0, y2, 1e-6)):
                continue

            matched = False
            for tx, ty, tz, tol in targets:
                if _xy_matches(x0, y0, tx, ty, tol) and _z_span_matches(z0, z2, tz, tol):
                    matched = True
                    break
            if not matched:
                continue

            target_ref = edge_ref
            break
        except Exception as exc:
            logger.debug("edge candidate evaluation failed", exc_info=exc)

    selection.clear()
    return target_ref


def main() -> None:
    # WARNING 이상만 표준 출력으로 보고 싶으면 유지, 더 자세히 보고 싶으면 DEBUG로 변경
    logging.basicConfig(level=logging.WARNING)

    caa = catia(co_initialise=True)
    caa.application.visible = True

    doc = caa.documents.add("Part")
    part = doc.part

    # PartBody 아래 스케치(= Pad 가능한 정석 위치)
    body = part.bodies.item("PartBody")
    xy_plane = part.origin_elements.plane_xy
    sketch = body.sketches.add(xy_plane)

    factory2d = sketch.open_edition()

    # -----------------------------
    # 파라미터 (mm)
    # -----------------------------
    W, H = 60.0, 40.0
    THK = 10.0

    # -----------------------------
    # 네모 생성 (라인별 독립 점)
    # -----------------------------
    p1s = factory2d.create_point(0.0, 0.0)
    p1e = factory2d.create_point(W, 0.0)
    l1 = factory2d.create_line(0.0, 0.0, W, 0.0)
    l1.start_point, l1.end_point = p1s, p1e

    p2s = factory2d.create_point(W, 0.0)
    p2e = factory2d.create_point(W, H)
    l2 = factory2d.create_line(W, 0.0, W, H)
    l2.start_point, l2.end_point = p2s, p2e

    p3s = factory2d.create_point(W, H)
    p3e = factory2d.create_point(0.0, H)
    l3 = factory2d.create_line(W, H, 0.0, H)
    l3.start_point, l3.end_point = p3s, p3e

    p4s = factory2d.create_point(0.0, H)
    p4e = factory2d.create_point(0.0, 0.0)
    l4 = factory2d.create_line(0.0, H, 0.0, 0.0)
    l4.start_point, l4.end_point = p4s, p4e

    constraints = sketch.constraints

    # 수평/수직
    constraints.add_mono_elt_cst(cst_index("catCstTypeHorizontality"), l1)
    constraints.add_mono_elt_cst(cst_index("catCstTypeVerticality"), l2)
    constraints.add_mono_elt_cst(cst_index("catCstTypeHorizontality"), l3)
    constraints.add_mono_elt_cst(cst_index("catCstTypeVerticality"), l4)

    # 코너 coincidence (On)
    ok12 = add_on(constraints, part, p1e, p2s)
    ok23 = add_on(constraints, part, p2e, p3s)
    ok34 = add_on(constraints, part, p3e, p4s)
    ok41 = add_on(constraints, part, p4e, p1s)

    # (0,0) ↔ 스케치 Origin
    sk_origin = get_sketch_origin(sketch)
    ok0 = add_on(constraints, part, p1s, sk_origin)

    # 치수 구속 (가능한 경우만)
    okW = add_length(constraints, l1, W)
    okH = add_length(constraints, l2, H)

    sketch.close_edition()
    part.update()

    # Pad 생성
    part.in_work_object = body
    sf = part.shape_factory
    pad = sf.add_new_pad(sketch, THK)
    pad.name = "Pad_Rect"
    part.update()

    # -------------------------------------------------
    # Fillet: point 3 (W,H)와 관련된 수직 모서리에 R=3mm
    # -------------------------------------------------
    fillet_radius_mm = 3.0
    edge_ref = find_vertical_edge_reference_at_xy(doc, part, body, x=W, y=H, z1=THK)
    if edge_ref is None:
        logger.warning("Could not find target vertical edge at (W,H); fillet skipped")
        fillet_created = False
    else:
        try:
            propag_mode = cat_fillet_edge_propagation.index("catMinimalFilletEdgePropagation")
            fillet = sf.add_new_solid_edge_fillet_with_constant_radius(edge_ref, propag_mode, fillet_radius_mm)
            fillet.name = "Fillet_P3_Vert_R3"
            part.update()
            fillet_created = True
        except Exception as exc:
            logger.warning("Failed to create fillet on target edge", exc_info=exc)
            fillet_created = False

    # 선택 검색이 되면 필렛 피처 생성 여부를 카운트로도 확인
    try:
        sel = doc.selection
        sel.clear()
        sel.search("'Part Design'.ConstRadEdgeFillet,all")
        logger.warning("ConstRadEdgeFillet count: %s", sel.count)
        sel.clear()
    except Exception:
        pass

    print("DONE")
    print(f"Corner On: 12={ok12}, 23={ok23}, 34={ok34}, 41={ok41}")
    print(f"Origin On: (0,0)->Origin = {ok0}")
    print(f"Dims set : W={okW}, H={okH}")
    print("Pad created:", pad.name)
    print(f"Fillet (P3 vertical) created: {fillet_created} (R={fillet_radius_mm}mm)")


if __name__ == "__main__":
    main()
