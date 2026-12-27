"""Draw the three primary comparisons. No interpolation between unobserved cases."""
import argparse
import hashlib
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
import numpy as np
from .feedback import compute, group, read

BLACK, BLUE, ORANGE, TEAL, PURPLE = "#17252F", "#145A92", "#B24817", "#007168", "#674C88"
COLORS = [BLUE, ORANGE, TEAL]
HATCH = ["", "///", "..."]


def style(chinese):
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    family = "DejaVu Sans"
    if chinese:
        family = next((f for f in ["Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "Source Han Sans CN"]
                       if f in fonts), None)
        if not family:
            raise RuntimeError("Install a Chinese font or use the default English labels.")
    return {"font.family": [family, "DejaVu Sans"], "font.size": 8.4, "axes.labelsize": 8.6,
            "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .7,
            "axes.edgecolor": BLACK, "text.color": BLACK, "axes.labelcolor": BLACK,
            "xtick.color": BLACK, "ytick.color": BLACK, "xtick.direction": "out",
            "ytick.direction": "out", "xtick.major.size": 2.5, "ytick.major.size": 2.5,
            "axes.unicode_minus": True, "legend.fontsize": 8.2, "legend.frameon": False,
            "pdf.fonttype": 42, "svg.fonttype": "path", "hatch.linewidth": .55,
            "mathtext.fontset": "stixsans", "savefig.facecolor": "white"}


def canvas(rows):
    fig, grid = plt.subplots(rows, 2, figsize=(6.54, 2.28*rows+.28))
    fig.subplots_adjust(left=.115, right=.982, bottom=.115 if rows==2 else .08,
                        top=.895 if rows==2 else .943, wspace=.42, hspace=.61)
    for k, ax in enumerate(grid.flat):
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#DCE2E6", lw=.55)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.text(-.18, 1.055, f"({chr(97+k)})", transform=ax.transAxes,
                fontsize=9, fontweight="bold", color=BLACK)
    return fig, list(grid.flat)


def zero(ax):
    ax.axhline(0, lw=.8, color=BLACK, zorder=2)
    ax.margins(y=.15)


def single(ax, labels, ys, color, ylabel, hatch=""):
    ax.bar(labels, ys, width=.52, facecolor=color, edgecolor="white", linewidth=.3, hatch=hatch)
    ax.set_ylabel(ylabel)
    zero(ax)


def bars(ax, labels, vectors, ylabel, totals=None):
    n = len(vectors)
    x = np.arange(len(labels))
    width = .77/(n + int(totals is not None))
    for j, ys in enumerate(vectors):
        ax.bar(x-.385+(.5+j)*width, ys, width=width*.95, color=COLORS[j],
               edgecolor="white", hatch=HATCH[j], linewidth=.3)
    if totals is not None:
        ax.plot(x+.385-.5*width, totals, "D", color=BLACK, markersize=4.4, zorder=6)
    ax.set_xticks(x, labels)
    ax.set_xlim(-.55, len(x)-.45)
    ax.set_ylabel(ylabel)
    zero(ax)


def handles(keys, total=True):
    h = [Patch(facecolor=c, edgecolor="white", hatch=h, label=l)
         for l,c,h in zip(keys, COLORS, HATCH)]
    if total:
        h.append(Line2D([], [], color=BLACK, ls="", marker="D", ms=4.5, label=r"$D_V$"))
    return h


def legend(fig, items):
    fig.legend(handles=items, ncol=len(items), loc="upper center",
               bbox_to_anchor=(.52,1), handlelength=1.9, columnspacing=2.2)


def draw(data, pairs, cn):
    terms, routes = compute(data, pairs)
    bycase = group(data)
    e = {r["case"]:r for r in terms}
    if [p["kind"] for p in routes[:4]] != ["mass","mass","mass","load"]:
        raise ValueError("Order the first four pairs: flow I, flow II, total flow, load")
    a, b, c, d = routes[0]["start"], routes[0]["end"], routes[1]["end"], routes[3]["end"]
    if [(p["start"],p["end"]) for p in routes[:4]] != [(a,b),(b,c),(a,c),(a,d)]:
        raise ValueError("Primary endpoints do not match")
    cases = [a,b,c,d]
    four = [a,c,d]
    if any(e[t]["states"] != 4 for t in four):
        raise ValueError("Incomplete four-state region comparison")
    text = lambda zh,en: zh if cn else en
    flow = [text("增流Ⅰ","Flow I"), text("增流Ⅱ","Flow II"),text("全程增流","Full flow")]
    load = [text("增载","Load")]
    fig, ax = canvas(2)
    line = [(BLACK,"o",":",text("试验","Measured")), (ORANGE,"^","--","M101"), (BLUE,"s","-","M111")]
    legend(fig,[Line2D([],[],color=k,marker=m,ls=ls,label=l,ms=4,lw=1.1) for k,m,ls,l in line])
    for j, (nodes,key,xlab,labels,part) in enumerate([
           ([a,b,c],"mass",text("供油质量流量","Oil mass flow")+r" / (kg s$^{-1}$)",flow,routes[:3]),
           ([a,d],"load",text("轴向载荷","Axial load")+" / kN",load,routes[3:4])]):
        top, low = ax[j], ax[j+2]
        x = [bycase[t]["M111"][key] for t in nodes]
        for i, (color,m,ls,_) in enumerate(line):
            mode = ["M111","M101","M111"][i]
            y = [bycase[t][mode]["observed" if not i else "outer"] for t in nodes]
            top.plot(x,y,color=color,marker=m,ls=ls,ms=4.7,lw=1.15)
            inc = [p[["measured","frozen","active"][i]] for p in part]
            low.plot(np.arange(len(inc)) - (.15 if not i else 0),inc,
                     marker=m,color=color,ls="",ms=5,zorder=6)
        top.set_xticks(x,[f"{v:.3f}" if not j else f"{v:.2f}" for v in x])
        top.set_xlabel(xlab)
        top.set_ylabel(text("外径温度","Outer ring")+r" $T_o$ / °C")
        top.margins(x=.11,y=.15)
        for k,p in enumerate(part):
            low.annotate("", xy=(k,p["active"]),xytext=(k,p["frozen"]),
                         arrowprops=dict(arrowstyle="->",lw=1.2,color=BLACK,shrinkA=3,shrinkB=3))
        low.set_xticks(range(len(labels)),labels)
        low.set_xlim(-.55,len(labels)-.55)
        low.set_ylabel(text("温升增量","Change")+r" $\Delta T_o$ / K")
        zero(low)
    yield "fig6",fig
    fig,ax=canvas(2)
    legend(fig,handles([r"$A_Q$",r"$A_R$",r"$A_{\Theta}$"]))
    single(ax[0],cases,[e[k]["q"] for k in cases],PURPLE,r"$q$ / kW")
    single(ax[1],cases,[e[k]["R"] for k in cases],TEAL,r"$R$ / (K kW$^{-1}$)","///")
    for axis,labels,part in [(ax[2],flow,routes[:3]),(ax[3],load,routes[3:4])]:
        bars(axis,labels,[[p[k] for p in part] for k in ("AQ","AR","Atheta")],
             text("输运分量","Terms")+" / K",[p["DV"] for p in part])
    yield "fig7",fig
    fig,ax=canvas(3)
    bars(ax[0],four,[[e[k][z] for k in four] for z in ("Ec","Ef")],
         text("单区贡献","Region effect")+" / K")
    single(ax[1],four,[e[k]["I"] for k in four],TEAL,r"$I_{cf}$ / K","...")
    fig.legend(handles=handles([r"$E_c$",r"$E_f$"],False),loc="upper center",
               bbox_to_anchor=(.31,1.005),ncol=2)
    for axis,p,label in zip(ax[2:4],routes[2:4],(flow[-1],load[0])):
        vals = [p[k] for k in ("dEc","dEf","dI")]
        for j,v in enumerate(vals):
            axis.bar(j,v,width=.68,color=COLORS[j],edgecolor="white",hatch=HATCH[j],linewidth=.3)
        axis.plot([3],[p["DV"]],"D",ms=4.7,color=BLACK)
        axis.set_xticks(range(4),[r"$\Delta E_c$",r"$\Delta E_f$",r"$\Delta I_{cf}$",r"$D_V$"])
        axis.set_ylabel(label+" / K")
        zero(axis)
    def change(k,field):
        return bycase[k]["M111"][field]-bycase[k]["Vc_only"][field]
    bars(ax[4],four,[[change(k,f) for k in four] for f in ("contact","guide","heat")],
         text("功率变化","Power change")+" / kW")
    ax[4].legend(handles=handles([text("接触","Contact"),text("引导","Guide"),text("总热源","Heat")],False),
                 ncol=3,loc="upper center",bbox_to_anchor=(.5,-.14),handlelength=1.25,columnspacing=1,fontsize=7.6)
    single(ax[5],four,[change(k,"cage") for k in four],PURPLE,
           text("架速变化","Cage speed change")+r" / (r min$^{-1}$)")
    yield "fig8",fig


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--zh",action="store_true")
    p.add_argument("--dpi",type=int,default=600)
    a=p.parse_args()
    files=[a.input/k for k in ("states.csv","pairs.csv")]
    data,pairs=map(read,files)
    meta={"matplotlib":matplotlib.__version__,"dpi":a.dpi,
          "input_sha256":{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in files}}
    a.output.mkdir(exist_ok=False,parents=True)
    with plt.rc_context(style(a.zh)):
        for name,fig in draw(data,pairs,a.zh):
            for ext in ("svg","pdf","png"):
                fig.savefig(a.output/(name+"."+ext),dpi=a.dpi,bbox_inches="tight",pad_inches=.045)
            plt.close(fig)
    (a.output/"manifest.json").write_text(json.dumps(meta,indent=2),encoding="utf8")


if __name__=="__main__":
    main()
