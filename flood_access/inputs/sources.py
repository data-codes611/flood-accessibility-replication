from pyproj import Transformer

CITIES = {
    "bristol": (51.4545, -2.5879),
    "york": (53.9590, -1.0820),
    "leicester": (52.6369, -1.1398),
    "nottingham": (52.9548, -1.1581),
    "sheffield": (53.3811, -1.4701),
}
TO_BNG = Transformer.from_crs(4326, 27700, always_xy=True)
MUNICIPALITIES = ("beijing", "tianjin", "shanghai", "chongqing")
