"""
make_figures_2_3_8.py
---------------------
Membuat:
  Gambar 2 : topologi MLP 3-256-256-6
  Gambar 3 : diagram alir Hybrid IK + failsafe
  Gambar 8 : galat dan waktu pelatihan 10 arsitektur (dataset S10000)

Jalankan:  python make_figures_2_3_8.py
Ganti bahasa label dengan mengubah LANG = "id" menjadi "en" (nanti saat naskah diterjemahkan).
Keluaran: PNG 300 dpi + SVG (vektor) di folder figures/
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon, Ellipse, Circle

LANG = "id"
OUT = "figures"
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.unicode_minus": False})

T = {
    "id": {
        "in": "Masukan", "h1": "Hidden layer 1", "h2": "Hidden layer 2", "out": "Keluaran",
        "neurons": "256 neuron\nReLU", "lin": "6 node\nlinear",
        "params": "Total parameter: 68.358", "atan": "atan2",
        "start": "Mulai: target P₁ … P_N",
        "init": "θ_prev ← [0, 0, 0]\nkontinu ← (‖P₂ − P₁‖ < 0,05 m)",
        "q_mode": "k = 1 atau\nkontinu = tidak?",
        "mlp": "MLP(P_k) → θ_NN\n(persamaan 7)",
        "fk": "e_NN = ‖P_k − FK(θ_NN)‖₂\n(persamaan 9)",
        "q_fs": "e_NN ≤ 0,3 m?",
        "acc": "θ₀ ← θ_NN\n(tebakan diterima)", "rej": "θ₀ ← θ_prev\n(tebakan ditolak)",
        "warm": "θ₀ ← θ_prev\n(warm start)", "set": "θ ← θ₀",
        "e": "e ← P_k − FK(θ)", "q_conv": "‖e‖ < 10⁻⁴ m\natau i = 50?",
        "upd": "Δθ = Jᵀ(JJᵀ + λ²I)⁻¹ e\nθ ← wrap(θ + αΔθ)\n(persamaan 8, 10)",
        "save": "θ_k ← θ ;  θ_prev ← θ", "q_end": "k = N?", "res": "Keluaran: θ₁ … θ_N",
        "yes": "ya", "no": "tidak", "next": "k ← k + 1",
        "g8_title_a": "(a) Galat sudut rata-rata (°)", "g8_title_b": "(b) Waktu pelatihan (s)",
        "g8_nodo": "tanpa dropout", "g8_do": "dropout 0,2", "g8_sel": "model terpilih",
        "g8_ytitle": "Arsitektur",
    },
    "en": {
        "in": "Input", "h1": "Hidden layer 1", "h2": "Hidden layer 2", "out": "Output",
        "neurons": "256 neurons\nReLU", "lin": "6 nodes\nlinear",
        "params": "Total parameters: 68,358", "atan": "atan2",
        "start": "Start: targets P₁ … P_N",
        "init": "θ_prev ← [0, 0, 0]\ncontinuous ← (‖P₂ − P₁‖ < 0.05 m)",
        "q_mode": "k = 1 or\ncontinuous = no?",
        "mlp": "MLP(P_k) → θ_NN\n(Eq. 7)",
        "fk": "e_NN = ‖P_k − FK(θ_NN)‖₂\n(Eq. 9)",
        "q_fs": "e_NN ≤ 0.3 m?",
        "acc": "θ₀ ← θ_NN\n(guess accepted)", "rej": "θ₀ ← θ_prev\n(guess rejected)",
        "warm": "θ₀ ← θ_prev\n(warm start)", "set": "θ ← θ₀",
        "e": "e ← P_k − FK(θ)", "q_conv": "‖e‖ < 10⁻⁴ m\nor i = 50?",
        "upd": "Δθ = Jᵀ(JJᵀ + λ²I)⁻¹ e\nθ ← wrap(θ + αΔθ)\n(Eq. 8, 10)",
        "save": "θ_k ← θ ;  θ_prev ← θ", "q_end": "k = N?", "res": "Output: θ₁ … θ_N",
        "yes": "yes", "no": "no", "next": "k ← k + 1",
        "g8_title_a": "(a) Mean joint-angle error (°)", "g8_title_b": "(b) Training time (s)",
        "g8_nodo": "no dropout", "g8_do": "dropout 0.2", "g8_sel": "selected model",
        "g8_ytitle": "Architecture",
    },
}[LANG]


def dec(x, nd=2):
    s = f"{x:.{nd}f}"
    return s.replace(".", ",") if LANG == "id" else s


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(os.path.join(OUT, name + ".svg"), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("OK:", name)


# ======================= GAMBAR 2 : topologi MLP =======================
def fig2():
    fig, ax = plt.subplots(figsize=(8.8, 4.6))
    ax.set_xlim(-0.9, 9.8); ax.set_ylim(-3.5, 3.4); ax.axis("off")
    xs = [0.0, 2.2, 4.4, 6.2]
    ys_in = [1.0, 0.0, -1.0]
    ys_h = [2.0, 1.1, 0.2, -0.7, -1.6]   # 4 node + elips pada posisi tengah
    show_h = [2.0, 1.1, -1.1, -2.0]
    ys_out = [2.0, 1.2, 0.4, -0.4, -1.2, -2.0]
    layers = [ys_in, show_h, show_h, ys_out]
    cols = ["#9ecae1", "#fdd49e", "#fdd49e", "#a1d99b"]
    # garis koneksi
    for L in range(3):
        for y1 in layers[L]:
            for y2 in layers[L + 1]:
                ax.plot([xs[L] + 0.17, xs[L + 1] - 0.17], [y1, y2], color="#bdbdbd", lw=0.5, zorder=1)
    for L in range(4):
        for y in layers[L]:
            ax.add_patch(Circle((xs[L], y), 0.17, fc=cols[L], ec="#444444", lw=0.8, zorder=3))
    for L in (1, 2):
        ax.text(xs[L], 0.0, "⋮", ha="center", va="center", fontsize=16, zorder=4)
    for y, lab in zip(ys_in, ["x", "y", "z"]):
        ax.text(xs[0] - 0.32, y, lab, ha="right", va="center", fontsize=10, style="italic")
    labs = ["sin θ₁", "cos θ₁", "sin θ₂", "cos θ₂", "sin θ₃", "cos θ₃"]
    for y, lab in zip(ys_out, labs):
        ax.text(xs[3] + 0.32, y, lab, ha="left", va="center", fontsize=9)
    # judul lapisan
    ax.text(xs[0], 3.05, T["in"] + "\n3 node", ha="center", va="center", fontsize=9, fontweight="bold")
    ax.text(xs[1], 3.05, T["h1"] + "\n" + T["neurons"].replace("\n", ", "), ha="center", va="center", fontsize=8.5, fontweight="bold")
    ax.text(xs[2], 3.05, T["h2"] + "\n" + T["neurons"].replace("\n", ", "), ha="center", va="center", fontsize=8.5, fontweight="bold")
    ax.text(xs[3], 3.05, T["out"] + "\n" + T["lin"].replace("\n", ", "), ha="center", va="center", fontsize=9, fontweight="bold")
    # blok atan2 -> sudut
    ax.annotate("", xy=(7.75, 0.0), xytext=(7.15, 0.0), arrowprops=dict(arrowstyle="-|>", lw=1.2, color="#222"))
    ax.add_patch(FancyBboxPatch((7.75, -0.55), 0.6, 1.1, boxstyle="round,pad=0.02", fc="#f0f0f0", ec="#444", lw=0.8))
    ax.text(8.05, 0.0, T["atan"], ha="center", va="center", fontsize=8, rotation=90)
    ax.annotate("", xy=(9.0, 0.0), xytext=(8.4, 0.0), arrowprops=dict(arrowstyle="-|>", lw=1.2, color="#222"))
    ax.text(9.15, 0.0, "θ₁\nθ₂\nθ₃", ha="left", va="center", fontsize=10)
    ax.text(3.6, -3.05, T["params"] + "   (3×256+256) + (256×256+256) + (256×6+6)",
            ha="center", va="center", fontsize=8.5)
    save(fig, "Gambar2_topologi_MLP")


# ======================= GAMBAR 3 : diagram alir =======================
def fig3():
    fig, ax = plt.subplots(figsize=(7.6, 11.2))
    ax.set_xlim(-0.4, 12.4); ax.set_ylim(-2.0, 15.6); ax.axis("off")
    C_IO, C_PR, C_DEC, C_ML, C_OK, C_BAD = "#d9ead3", "#fff2cc", "#e8e0f5", "#dbe9f6", "#d9f0d9", "#f8d7d7"

    def box(x, y, w, h, text, fc=C_PR, fs=8):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                    fc=fc, ec="#333", lw=0.9, zorder=3))
        ax.text(x, y, text, ha="center", va="center", fontsize=fs, zorder=4)

    def oval(x, y, w, h, text, fc=C_IO):
        ax.add_patch(Ellipse((x, y), w, h, fc=fc, ec="#333", lw=0.9, zorder=3))
        ax.text(x, y, text, ha="center", va="center", fontsize=8, zorder=4)

    def dia(x, y, w, h, text, fc=C_DEC):
        ax.add_patch(Polygon([(x, y + h / 2), (x + w / 2, y), (x, y - h / 2), (x - w / 2, y)],
                             closed=True, fc=fc, ec="#333", lw=0.9, zorder=3))
        ax.text(x, y, text, ha="center", va="center", fontsize=7.8, zorder=4)

    def line(pts, arrow=True, label=None, lpos=None, ha="center"):
        xs, ys = zip(*pts)
        ax.plot(xs[:-1] if arrow else xs, ys[:-1] if arrow else ys, color="#222", lw=1.0, zorder=2)
        if arrow:
            ax.annotate("", xy=pts[-1], xytext=pts[-2], arrowprops=dict(arrowstyle="-|>", lw=1.0, color="#222"), zorder=2)
            # segmen terakhir tidak digambar ganda
        if label:
            ax.text(lpos[0], lpos[1], label, fontsize=7.5, ha=ha, va="center", zorder=5,
                    bbox=dict(fc="white", ec="none", pad=0.6))

    XC = 6.2
    # alur utama atas
    oval(XC, 15.0, 5.0, 0.8, T["start"])
    box(XC, 13.9, 6.6, 1.0, T["init"])
    dia(XC, 12.0, 4.4, 1.8, T["q_mode"])
    line([(XC, 14.6), (XC, 14.4)])
    line([(XC, 13.4), (XC, 12.9)])

    # cabang kiri (MLP + failsafe)
    XL = 3.4
    line([(XC - 2.2, 12.0), (XL, 12.0), (XL, 11.35)])
    ax.text(4.6, 12.28, T["yes"], fontsize=7.5, ha="center", va="center")
    box(XL, 10.85, 4.4, 1.0, T["mlp"], fc=C_ML)
    box(XL, 9.45, 4.4, 1.0, T["fk"], fc=C_ML)
    line([(XL, 10.35), (XL, 9.95)])
    dia(XL, 7.9, 4.0, 1.6, T["q_fs"])
    line([(XL, 8.95), (XL, 8.7)])
    XA, XB = 1.7, 5.1
    box(XA, 6.2, 2.3, 1.0, T["acc"], fc=C_OK, fs=7.4)
    box(XB, 6.2, 2.3, 1.0, T["rej"], fc=C_BAD, fs=7.4)
    line([(XL - 2.0, 7.9), (XA, 7.9), (XA, 6.7)])
    ax.text(XA + 0.35, 7.25, T["yes"], fontsize=7.5, ha="left", va="center")
    line([(XL + 2.0, 7.9), (XB, 7.9), (XB, 6.7)])
    ax.text(XB + 0.35, 7.25, T["no"], fontsize=7.5, ha="left", va="center")

    # cabang kanan (warm start)
    XR = 9.9
    line([(XC + 2.2, 12.0), (XR, 12.0), (XR, 7.6)])
    ax.text(8.3, 12.28, T["no"], fontsize=7.5, ha="center", va="center")
    box(XR, 7.1, 3.0, 1.0, T["warm"], fc=C_PR)

    # penggabungan (bus) -> theta <- theta0
    XM = XC
    BUS = 5.25
    for xs_, y0 in ((XA, 5.7), (XB, 5.7), (XR, 6.6)):
        ax.plot([xs_, xs_], [y0, BUS], color="#222", lw=1.0, zorder=2)
    ax.plot([XA, XR], [BUS, BUS], color="#222", lw=1.0, zorder=2)
    box(XM, 4.6, 3.2, 0.8, T["set"])
    line([(XM, BUS), (XM, 5.0)])

    # loop DLS
    box(XM, 3.55, 3.6, 0.8, T["e"])
    line([(XM, 4.2), (XM, 3.95)])
    dia(XM, 2.0, 4.0, 1.7, T["q_conv"])
    line([(XM, 3.15), (XM, 2.85)])
    box(10.3, 2.0, 3.7, 1.5, T["upd"], fc=C_ML, fs=7.4)
    line([(XM + 2.0, 2.0), (10.3 - 1.85, 2.0)])
    ax.text(8.45, 2.25, T["no"], fontsize=7.5, ha="center", va="center")
    line([(10.3, 2.75), (10.3, 3.55), (XM + 1.8, 3.55)])
    # keluar loop
    box(XM, 0.45, 4.2, 0.8, T["save"], fc=C_OK)
    line([(XM, 1.15), (XM, 0.85)])
    ax.text(XM + 0.3, 1.02, T["yes"], fontsize=7.5, ha="left", va="center")
    dia(XM, -0.95, 3.2, 1.5, T["q_end"])
    line([(XM, 0.05), (XM, -0.2)])
    # tidak -> kembali ke atas (masuk sebelum diagram keputusan mode)
    LX = -0.1
    ax.plot([XM - 1.6, LX], [-0.95, -0.95], color="#222", lw=1.0, zorder=2)
    ax.plot([LX, LX], [-0.95, 13.15], color="#222", lw=1.0, zorder=2)
    line([(LX, 13.15), (XC, 13.15)])
    ax.text(2.2, -0.7, T["no"], fontsize=7.5, ha="center", va="center")
    ax.text(LX, 6.0, T["next"], fontsize=7.5, rotation=90, va="center", ha="center",
            bbox=dict(fc="white", ec="none", pad=0.8), zorder=5)
    # ya -> selesai
    oval(10.4, -0.95, 3.8, 0.8, T["res"])
    line([(XM + 1.6, -0.95), (10.4 - 1.9, -0.95)])
    ax.text(8.0, -0.7, T["yes"], fontsize=7.5, ha="center", va="center")
    save(fig, "Gambar3_diagram_alir_Hybrid_IK")


# ======================= GAMBAR 8 : 10 arsitektur =======================
def fig8():
    arch = [
        ("2×[64,64]", 0.2, 8.1655, 57.84), ("2×[128,128]", 0.2, 7.2940, 64.67),
        ("2×[256,256]", 0.2, 7.6343, 90.06), ("2×[64,128]", 0.2, 8.1230, 41.31),
        ("2×[256,256]", 0.0, 4.7100, 72.22), ("3×[64,64,64]", 0.2, 8.4245, 48.38),
        ("3×[128,128,128]", 0.2, 8.2282, 89.23), ("3×[256,256,256]", 0.2, 10.1246, 104.61),
        ("3×[64,128,256]", 0.2, 8.6326, 55.14), ("3×[256,256,256]", 0.0, 4.8917, 99.35),
    ]
    # "arch" dibaca dari urutan Tabel 2 (No. 1-10)
    labels = [f"{i + 1}. {a[0]}" + ("" if a[1] > 0 else "*") for i, a in enumerate(arch)]
    err = np.array([a[2] for a in arch]); tm = np.array([a[3] for a in arch])
    col = ["#7f8c8d" if a[1] > 0 else "#2e86c1" for a in arch]
    col[4] = "#e67e22"  # model terpilih
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.6), sharey=True)
    y = np.arange(len(arch))[::-1]
    for ax, vals, title, nd in ((axes[0], err, T["g8_title_a"], 2), (axes[1], tm, T["g8_title_b"], 1)):
        ax.barh(y, vals, color=col, edgecolor="#333", lw=0.5, height=0.7)
        for yi, v in zip(y, vals):
            ax.text(v + vals.max() * 0.01, yi, dec(v, nd), va="center", fontsize=7.5)
        ax.set_title(title, fontsize=9.5, loc="left")
        ax.set_xlim(0, vals.max() * 1.16)
        ax.grid(axis="x", ls=":", alpha=0.5); ax.set_axisbelow(True)
        ax.tick_params(axis="x", labelsize=8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_yticks(y); axes[0].set_yticklabels(labels, fontsize=8)
    axes[0].set_ylabel(T["g8_ytitle"], fontsize=9)
    from matplotlib.patches import Patch
    axes[1].legend(handles=[Patch(fc="#7f8c8d", ec="#333", label=T["g8_do"]),
                            Patch(fc="#2e86c1", ec="#333", label=T["g8_nodo"] + " (*)"),
                            Patch(fc="#e67e22", ec="#333", label=T["g8_sel"])],
                   fontsize=7.5, loc="lower right", frameon=False)
    fig.tight_layout()
    save(fig, "Gambar8_perbandingan_arsitektur")


if __name__ == "__main__":
    fig2(); fig3(); fig8()