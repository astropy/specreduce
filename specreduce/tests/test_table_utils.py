import pytest
from astropy.table import Table

from specreduce.table_utils import sort_table_by_element, sort_table_by_wavelength


@pytest.fixture
def sample_line_table():
    return Table(
        {
            "Element": ["He I", "Ne I", "Ar I", "He I", "Fe I"],
            "Wavelength": [3888.6, 5852.5, 6965.4, 5875.6, 4383.5],
        }
    )


def test_sort_table_by_element(sample_line_table):
    result = sort_table_by_element(sample_line_table, ["He I", "Ar I"])
    assert list(result["Element"]) == ["He I", "He I", "Ar I"]
    assert list(result["Wavelength"]) == [3888.6, 5875.6, 6965.4]


def test_sort_table_by_wavelength(sample_line_table):
    result = sort_table_by_wavelength(sample_line_table, 4000.0, 6000.0)
    assert list(result["Element"]) == ["Ne I", "He I", "Fe I"]
    assert list(result["Wavelength"]) == [5852.5, 5875.6, 4383.5]

    # Bounds are inclusive
    inclusive = sort_table_by_wavelength(sample_line_table, 3888.6, 4383.5)
    assert list(inclusive["Wavelength"]) == [3888.6, 4383.5]


def test_sort_table_by_wavelength_invalid_bounds(sample_line_table):
    with pytest.raises(AssertionError, match="Minimum wavelength greater than maximum wavelength"):
        sort_table_by_wavelength(sample_line_table, 6000.0, 4000.0)
