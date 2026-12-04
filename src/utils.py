"""Small shared helpers: saving tables (CSV + LaTeX) and figures."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from . import config as C

plt.rcParams.update({"figure.dpi": 110, "savefig.bbox": "tight", "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False})


def save_table(df, name, index=False, float_format="%.4f", caption=None):
    df.to_csv(C.TABLES / f"{name}.csv", index=index)
    tex = df.to_latex(index=index, float_format=float_format, escape=True,
                      caption=caption, label=f"tab:{name}")
    (C.TABLES / f"{name}.tex").write_text(tex)
    return df


def save_fig(fig, name):
    fig.savefig(C.FIGURES / f"{name}.pdf")
    fig.savefig(C.FIGURES / f"{name}.png", dpi=150)
    plt.close(fig)
