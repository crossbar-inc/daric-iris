"""Read-only retained-image adapter for the normal UI; never a complete run package."""
from pathlib import Path

from iris_core import review_package
from iris_core.hashing import file_sha256
from iris_core.imageio import read_png

from .run_model import RunModel


class ReviewModel(RunModel):
    compact = True

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.review = review_package.validate_manifest(self._json("manifest.json"))
        self.manifest = self._json(self.review["generation"]["manifest"])
        self.files = {f["path"]: f for f in self.review["files"]}
        self.images = {im["path"]: im for im in self.review["images"]}
        self.registration = self._json("provenance/registration.json")
        self.geometry = self.review["geometry"]
        self.frames = {int(f["source_slot"]): f for f in self._json("provenance/frames.json")["frames"]}
        self.translations = {int(t["source_slot"]): t for t in self.registration["translations"]}
        self.products = {p["name"]: p for p in self.manifest["products"] if p["image"] in self.images}
        self._maps = {}

    @property
    def status(self):
        return {**self.manifest["status"], "source_verification": "unavailable in compact archive"}

    def image(self, product):
        return review_package.load_image(self.root, self.images[self.products[product]["image"]])[0]

    def valid_mask(self, product):
        return review_package.load_image(self.root, self.images[self.products[product]["image"]])[1]

    def retained_file(self, rel):
        expected = self.files.get(rel)
        if expected is None:
            raise ValueError("File was omitted from compact archive: " + rel)
        path = review_package.member(self.root, rel)
        if file_sha256(path) != expected["sha256"]:
            raise ValueError("Retained file changed: " + rel)
        return path

    def map(self, rel):
        if rel not in self.files:
            return None
        self.retained_file(rel)
        return super().map(rel)

    def saved_view(self, record):
        im = self.images.get(record["output"]["path"])
        if im is None or im["sha256"] != record["output"]["sha256"] or im["class"] != record["class"]:
            raise ValueError("Saved image is not bound to this compact archive")
        pixels, _ = review_package.load_image(self.root, im)
        outs = record.get("outputs", {})
        frames = read_png(self.retained_file(outs["frames_averaged"]["path"])) if "frames_averaged" in outs else None
        blend = read_png(self.retained_file(outs["blend"]["path"])) > 0 if "blend" in outs else None
        return pixels, (frames, blend)

    def slot_map(self, product):
        raise ValueError(review_package.LIMITATION)

    def source_frame(self, slot):
        raise ValueError(review_package.LIMITATION)

    def lookup(self, product, x, y):
        raise ValueError(review_package.LIMITATION)
