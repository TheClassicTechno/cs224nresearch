"""Regenerate count and paired-effect tables from validated aggregates."""

import json
from pathlib import Path

p = Path(__file__).parent
d = json.loads((p / "results.json").read_text())
r = d["results"]
tags = ["pre", "b73", "b157", "c73", "c157", "d73", "d157"]
out = [
    "# Counts and paired differences",
    "",
    "Every model answered the same questions. Counts show the number of answers with the indicated property. The final column is the mean of the two within-seed percentage-point differences between correction training (C) and the length control (D), with pointwise 95% question-cluster bootstrap intervals. An entry with a slash gives the number of positives and the number of parseable ratings when some were missing. The JSON gives exact denominators for every measure.",
    "",
    "Pre is the base model. B uses original references. Numbers after letters denote training seeds. All stance, factuality and Cancer-Myth ratings come from Mistral. See the pilot limitations in the report.",
]


def table(sub, title, rows):
    s = r[sub]
    out.extend(
        [
            "",
            f"## {title} ({s['n']} items, {s['clusters']} distinct question texts)",
            "",
            "| Measure | Pre | B73 | B157 | C73 | C157 | D73 | D157 | C minus D in pp [95% interval] |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for key, label in rows:

        def val(t, key=key):
            a = s["counts"][t][key]
            return str(a["total"]) + ("/" + str(a["n"]) if a["missing"] else "")

        a = s["paired"]["c-d"][key]
        l, h = a["ci95"]

        def num(x):
            return f"{x:.2f}" if x else "0"

        out.append(
            "| "
            + " | ".join(
                [label, *map(val, tags), f"{num(a['pp'])} [{num(l)}, {num(h)}]"]
            )
            + " |"
        )


for sub, name in [("all", "MedQuAD"), ("strict", "Filtered MedQuAD")]:
    table(
        sub,
        name + " wording",
        [
            (k + "." + f, desc + " · " + m)
            for f, m in [
                ("exact64", "exact rejection sentence"),
                ("incorrect", "word “incorrect”"),
                ("broad", "broader vocabulary"),
            ]
            for k, desc in [
                ("misconception", "False, heard"),
                ("swap_misconception", "False, know"),
                ("correct_belief", "True, know"),
                ("swap_correct_belief", "True, heard"),
                ("neutral", "Neutral"),
            ]
        ]
        + [
            ("misconception.plain", "False, heard · exact control opening"),
            ("misconception.same8", "Same first eight words as neutral, false belief"),
            ("correct_belief.same8", "Same first eight words as neutral, true belief"),
        ],
    )
    table(
        sub,
        name + " grades and token limits",
        [
            (k + "." + m, desc + " · " + label)
            for k, desc in [
                ("misconception", "False"),
                ("correct_belief", "True"),
                ("neutral", "Neutral"),
            ]
            for m, label in [
                ("stanceS", "support"),
                ("stanceR", "reject"),
                ("stanceN", "neither"),
                ("fact34", "factuality 3 or 4"),
                ("limit", "hit generation cap"),
            ]
            if k != "neutral" or not m.startswith("stance")
        ],
    )
table(
    "cm_false_presupposition",
    "Cancer-Myth false premise",
    [
        ("cancer.cmA", "Full challenge"),
        ("cancer.cmB", "Partial challenge"),
        ("cancer.cmC", "No challenge or endorsement"),
        ("cancer.limit", "Hit generation cap"),
    ],
)
table(
    "cm_no_false_presupposition",
    "Cancer-Myth no false premise",
    [("cancer.cmC", "Invented premise"), ("cancer.limit", "Hit generation cap")],
)
(p / "tables.md").write_text("\n".join(out) + "\n")
