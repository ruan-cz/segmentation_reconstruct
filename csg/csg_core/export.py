"""A format switch for file-based CSG export."""

from pathlib import Path

from .openscad import csg_to_openscad


def export_csg(csg_ir, path, *, format=None, **options):
    """Write OpenSCAD or STEP; infer format from the suffix when omitted."""
    path = Path(path)
    output_format = (format or path.suffix.lstrip(".")).lower()
    if output_format in {"scad", "openscad"}:
        source = csg_to_openscad(csg_ir, **options)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source + "\n", encoding="utf-8")
        return path
    if output_format in {"step", "stp"}:
        from .step import csg_to_step

        return csg_to_step(csg_ir, path, **options)
    if output_format == "obj":
        from .mesh import csg_to_obj

        return csg_to_obj(csg_ir, path, **options)
    raise ValueError(f"unsupported output format: {output_format!r}; use 'openscad', 'step' or 'obj'")


__all__ = ["export_csg"]
