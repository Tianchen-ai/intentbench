from intentbench.product_catalog import PRODUCT_FAMILIES, PRODUCT_WORKLOADS, product_catalog
from intentbench.registry import workloads


def test_product_catalog_has_eight_families_and_three_real_workloads_each():
    assert len(PRODUCT_FAMILIES) == 8
    assert all(len(items) >= 3 and len(set(items)) == len(items) for items in PRODUCT_FAMILIES.values())
    assert len(PRODUCT_WORKLOADS) >= 24
    assert set(product_catalog(workloads())) == set(PRODUCT_FAMILIES)
