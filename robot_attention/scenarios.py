"""Export explicitly hypothetical grid-world scenarios, not metric reconstructions."""

from xml.etree.ElementTree import Element, SubElement, tostring


def scenario(prediction):
    return {
        "kind": "hypothetical_navigation_test",
        "source": {k: prediction[k] for k in ("video_id", "frame_id", "object_id")},
        "category": prediction["category"],
        "geometry_assumption": "fixed illustrative obstacle, not recovered from footage",
        "robot": [0, 0],
        "goal": [0, 6],
        "obstacle": [0, 3],
        "review_required": True,
    }


def sdf(s):
    root = Element("sdf", version="1.7")
    world = SubElement(root, "world", name="hypothetical_hazard")
    model = SubElement(world, "model", name="obstacle")
    SubElement(model, "static").text = "true"
    SubElement(model, "pose").text = f"{s['obstacle'][0]} {s['obstacle'][1]} 0.5 0 0 0"
    link = SubElement(model, "link", name="body")
    for kind in ("collision", "visual"):
        geo = SubElement(SubElement(link, kind, name=kind), "geometry")
        SubElement(SubElement(geo, "box"), "size").text = "1 1 1"
    return tostring(root, encoding="unicode")
