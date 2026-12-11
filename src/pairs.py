import pandas as pd


def patient_table(cohort):
    return pd.DataFrame({
        "patient_id": cohort["ids"], "patient_idx": cohort["patient_idx"],
        "subtype": cohort["subtype"], "cnv_group": cohort["cnv_group"],
    })


def make_pairs(methyl, partners, rng):
    """Choose one partner per methylation patient. Partners may be reused."""
    rows = []
    for patient in methyl.itertuples(index=False):
        same_subtype = partners.loc[
            (partners["subtype"] == patient.subtype) & (partners["patient_id"] != patient.patient_id)
        ]
        if same_subtype.empty:
            raise ValueError(f"No partner with subtype {patient.subtype} for {patient.patient_id}")
        candidates = same_subtype.loc[same_subtype["cnv_group"] == patient.cnv_group]
        match_type = "subtype_and_cnv"
        if candidates.empty:
            candidates = same_subtype
            match_type = "subtype_only"
        partner = candidates.iloc[rng.integers(len(candidates))]
        rows.append({
            "methyl_id": patient.patient_id, "partner_id": partner["patient_id"],
            "methyl_idx": patient.patient_idx, "partner_idx": partner["patient_idx"],
            "subtype": patient.subtype, "methyl_cnv_group": patient.cnv_group,
            "partner_cnv_group": partner["cnv_group"], "match_type": match_type,
        })
    return pd.DataFrame(rows)


def pair_stats(pairs):
    stats = pairs.assign(subtype_only=pairs["match_type"] == "subtype_only")
    return stats.groupby(["split", "partner"], as_index=False, sort=False).agg(
        pairs=("methyl_id", "size"),
        unique_methyl=("methyl_id", "nunique"),
        unique_partners=("partner_id", "nunique"),
        subtype_only_count=("subtype_only", "sum"),
        subtype_only_fraction=("subtype_only", "mean"),
    )
