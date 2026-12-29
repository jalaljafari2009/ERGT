"""Reproduce the review copy and validate the relation in each numbered example."""
from pathlib import Path

from language import FRAMES, check_frame, require

HERE = Path(__file__).resolve().parent
EXAMPLES = [("Grace","Tara","female","sister"), ("Amir","Lina","male","aunt"),
            ("Rina","Basil","female","son"), ("Ivan","Alex","male","uncle")]
CORRECTED = {
    80: "Ivan went fishing with his uncle, a neighbor of mine named Alex.",
    93: "The sister of Grace is Tara, who grows yellow roses.",
    94: "The aunt of Amir is Lina, who rang the harbor bell.",
    95: "The son of Rina is Basil, who is working the night shift.",
    96: "The uncle of Ivan is Alex, who signed the petition.",
    97: "The sister of Grace is Tara, who knows the shortcut.",
    98: "The aunt of Amir is Lina, who ordered a bowl of noodles.",
    103: "At registration, Rina presented Basil as her son.",
}


def examples():
    i = 0
    for split,groups in FRAMES.items():
        for shape,frames in groups.items():
            for frame in frames:
                a,b,gender,word = EXAMPLES[i%4]
                i += 1
                sentence = check_frame(frame,shape,word,gender).format(A=a,B=b)
                if i in CORRECTED:
                    require(sentence==CORRECTED[i], i)
                yield i,split,shape,sentence,f"{a} / {b} / {word}"
    require(i==104, "unexpected frame count")


def markdown():
    lines = ["# T42 frame review", "",
             "Read each example as an assertion that the second listed person is the stated relative of the first.",
             "Items 99 to 104 record a speaker's claim. They do not verify a real family relationship.",
             "The separate change log records the eight edits. All boxes await the author's final inspection.", ""]
    section = group = None
    for i,split,shape,text,pair in examples():
        if section!=split:
            lines.extend(["", "## "+split])
            section = split
        if group!=shape:
            lines.extend(["", "### "+shape,""])
            group = shape
        lines.append(f"- [ ] {i}. {text} ({pair})")
    return "\n".join(lines)+"\n"


if __name__=="__main__":
    # Never overwrite a reviewer's work.
    with (HERE/"Frame_review.md").open("x",encoding="utf-8",newline="\n") as stream:
        stream.write(markdown())
