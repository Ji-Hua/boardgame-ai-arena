"""Every text of the import has its English, and the English is English."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import re

HAN = re.compile('[一-鿿]')
LEGACY = Path(__file__).resolve().parents[1] / 'legacy'


def load(name):
    spec = spec_from_file_location(f'legacy_{name}', LEGACY / f'{name}.py')
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def texts():
    cards = load('cards')
    found = [v for card in cards.CARDS for v in card.values()] + [v for row in cards.BRANCHES.values() for v in row] + [v for row in cards.EXPERIMENTS.values() for v in row]
    return {v for v in found if isinstance(v, str) and HAN.search(v)}


def test_every_text_of_the_import_has_its_english():
    english = load('english').ENGLISH
    missing = sorted(t for t in texts() if not english.get(t))
    assert not missing, missing


def test_the_english_has_no_chinese_left_and_nothing_unused():
    english = load('english').ENGLISH
    assert not [v for v in english.values() if HAN.search(v)]
    assert not set(english) - texts()
