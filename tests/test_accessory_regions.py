from app.services.accessory_search import accessory_kind, region_score
from app.services.frame_processing import Detection, FrameProcessingService


def test_accessory_evidence():
    assert accessory_kind("戴眼镜的人") == "glasses"
    assert accessory_kind("戴墨镜") == "shades"
    assert accessory_kind("手提包") == "bag"
    assert accessory_kind("背包") is None
    assert region_score("glasses", (.42, .31, .39)) == .42
    assert region_score("shades", (.42, .31, .39)) is None
    assert region_score("shades", (.32, .41, .29)) == .41
    assert region_score("glasses", (.42, .40, .43)) is None
    assert region_score("bag", (.34, .23)) == .34
    assert region_score("bag", (.34, .33)) is None


def test_drop_edge_fragments_only_with_better_subject(monkeypatch):
    service = object.__new__(FrameProcessingService)
    monkeypatch.setattr(service, "_is_quality_detection", lambda *args: True)

    def person(x, y, width, height):
        return Detection(dict(x=x, y=y, width=width, height=height), .9)

    main = person(127, 549, 598, 976)
    second = person(755, 400, 270, 920)
    edges = [person(106, 1, 327, 741), person(984, 16, 96, 818), person(1014, 10, 66, 826)]
    check = service.quality_filter_detections
    assert check([main, *edges], 1080, 1580) == [main]
    assert check([main, *edges, second], 1080, 1580) == [main, second]
    assert check(edges, 1080, 1580) == edges
    assert check([edges[0]], 1080, 1580) == [edges[0]]
