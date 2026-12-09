FSCORE_FEATURES = [
    "ch_rsst", "dch_rec", "dch_inv", "soft_assets", "ch_cs", "ch_roa", "issue",
]

RAW_FEATURES = [
    "act", "ap", "at", "ceq", "che", "cogs", "csho", "dlc", "dltis", "dltt",
    "dp", "ib", "invt", "ivao", "ivst", "lct", "lt", "ni", "ppegt", "pstk",
    "re", "rect", "sale", "sstk", "txp", "txt", "xint", "prcc_f",
]

RATIO_FEATURES = [
    "dch_wc", "ch_rsst", "dch_rec", "dch_inv", "soft_assets", "ch_cs", "ch_cm",
    "ch_roa", "ch_fcf", "bm", "dpi", "reoa", "EBIT", "issue",
]

ALL_FEATURES = RAW_FEATURES + RATIO_FEATURES