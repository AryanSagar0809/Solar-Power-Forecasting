import importlib, sys
print("Python:", sys.version.split()[0])
libs = ["pandas","numpy","matplotlib","seaborn","plotly","statsmodels",
        "sklearn","scipy","tensorflow","joblib","streamlit","ipykernel"]
bad = []
for name in libs:
    try:
        m = importlib.import_module(name)
        print(f"OK   {name:12s} {getattr(m,'__version__','')}")
    except Exception as e:
        print(f"FAIL {name:12s} {e}"); bad.append(name)
print("\nALL GOOD" if not bad else f"\nFix these: {bad}")