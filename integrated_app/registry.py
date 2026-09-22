import streamlit as st

# We lazily import adapters to avoid loading PyTorch/models until they are actually needed
# Actually, since we use Streamlit caching, we can instantiate them and cache them.

@st.cache_resource
def get_adapter(property_name: str):
    from integrated_app.adapters import ToxCastAdapter, DelaneyAdapter, BindingDBAdapter, QM9Adapter
    
    if property_name == "ToxCast Assay Activity":
        return ToxCastAdapter()
    elif property_name == "Delaney / ESOL Solubility":
        return DelaneyAdapter()
    elif property_name.startswith("BindingDB"):
        endpoint = property_name.split("—")[1].strip()
        return BindingDBAdapter(endpoint)
    elif property_name == "QM9 — Dipole Moment":
        return QM9Adapter()
    else:
        raise ValueError(f"Unknown property: {property_name}")

PROPERTY_GROUPS = {
    "TOXICITY": [
        "ToxCast Assay Activity"
    ],
    "SOLUBILITY": [
        "Delaney / ESOL Solubility"
    ],
    "DRUG-TARGET INTERACTION": [
        "BindingDB — EC50",
        "BindingDB — IC50",
        "BindingDB — Kd",
        "BindingDB — Ki"
    ],
    "QUANTUM / CHEMICAL PROPERTIES": [
        "QM9 — Dipole Moment"
    ]
}

def get_all_properties():
    all_props = []
    for group, props in PROPERTY_GROUPS.items():
        all_props.extend(props)
    return all_props
