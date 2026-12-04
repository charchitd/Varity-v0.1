"""Paired empirical study: chunking ON vs OFF, long-document architecture (v0.3.0).

Design
------
6 distinct long-form biographical documents (no padding/duplicated text —
each paragraph is unique content, unlike the earlier pilot in
long_doc_validation.py). Each document contains >20 genuine factual
sentences (claims) plus exactly ONE fabricated sentence inserted at index
>= 20 — i.e. past the production-default `max_claims=20` cutoff that a
single whole-document decompose call would apply.

Each document is run twice, at identical settings except chunking. The
variable that actually matters for the hypothesis — max_claims — is left
at its real production default (20) in BOTH conditions. The documents
here (~350-450 tokens each) are shorter than the library's 800-token
default chunk_threshold_tokens, so chunk_threshold_tokens is scaled down
for this study (200 tokens) purely to make a modest, cheap-to-run document
register as "long" to the chunking subsystem — this is a cost-driven scale
of the length knob only, not of max_claims, which stays at the real
production value:
  - chunk_off: chunk_threshold_tokens=10_000 (never chunks; mirrors
    pre-v0.3.0 behavior; max_claims=20 applies globally, over the WHOLE
    document in one decompose call).
  - chunk_on:  chunk_threshold_tokens=200 (chunks this document into
    several pieces; max_claims=20 applies PER CHUNK).

Outcomes (per document, per condition):
  - claims_decomposed: total claims the decomposer produced.
  - error_reached: whether any decomposed claim's source_span covers the
    fabricated sentence's character range (a precondition for detection —
    you cannot verify a claim you never decomposed).
  - error_flagged: whether the fabricated sentence's claim was flagged.

Statistics:
  - McNemar's exact (binomial) test on the paired binary outcome
    `error_flagged`, comparing chunk_on vs chunk_off across the 6 documents.
  - Wilcoxon signed-rank test on the paired continuous outcome
    `claims_decomposed`.

This is a small-n (n=6) pilot — reported as such. It removes the max_claims
confound from the earlier n=3 pilot (long_doc_validation.py) by using the
production default (20) and placing the fabricated sentence specifically
past that cutoff, and removes the duplicated-text artifact by using unique
paragraph content throughout.
"""
import asyncio
import json
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, _REPO_ROOT)

from dotenv import dotenv_values

_env = dotenv_values(os.path.join(_HERE, ".env"))

from varity import Varity, VarityConfig
from varity.providers.openai import OpenAIProvider

API_KEY = _env["OPENROUTER_API_KEY"]
PROVIDER_MODEL = "openai/gpt-4o-mini"
BASE_URL = "https://openrouter.ai/api/v1/chat/completions"


def _doc(sentences: list[str], error_sentence: str, error_index: int) -> dict:
    """Builds a document from a flat sentence list with one fabricated
    sentence inserted at `error_index` (0-based, among the real sentences)."""
    all_sentences = sentences[:error_index] + [error_sentence] + sentences[error_index:]
    # Paragraph every 3 sentences for natural chunk boundaries.
    paras = [
        " ".join(all_sentences[i : i + 3]) for i in range(0, len(all_sentences), 3)
    ]
    text = "\n\n".join(paras)
    err_start = text.index(error_sentence)
    err_end = err_start + len(error_sentence)
    return {"text": text, "error_span": (err_start, err_end), "n_real_sentences": len(sentences)}


DOCS = {
    "newton": _doc(
        sentences=[
            "Isaac Newton was an English mathematician, physicist, and astronomer.",
            "He was born in Woolsthorpe, Lincolnshire, in 1643.",
            "Newton studied at Trinity College, Cambridge, starting in 1661.",
            "He was strongly influenced by Descartes, Copernicus, Galileo, and Kepler.",
            "During the plague years of 1665 and 1666, Newton worked from his family home.",
            "He developed his early theories on calculus during this period.",
            "Newton formulated the three laws of motion that still bear his name.",
            "These laws underpin classical mechanics taught in schools today.",
            "He also demonstrated that white light is composed of a spectrum of colors.",
            "This was shown by passing light through a glass prism.",
            "In 1669, Newton was appointed the second Lucasian Professor of Mathematics.",
            "He held this Cambridge position for over thirty years.",
            "Newton's most famous work is the Philosophiae Naturalis Principia Mathematica.",
            "It was published in 1687 and laid out his law of universal gravitation.",
            "The book established him as a leading figure of the scientific revolution.",
            "Newton also conducted extensive research into alchemy throughout his life.",
            "He served as Warden and then Master of the Royal Mint.",
            "In this role he oversaw a major recoinage of English currency.",
            "Newton was elected President of the Royal Society in 1703.",
            "He held that position until his death in 1727.",
            "Newton was knighted by Queen Anne in 1705.",
            "He is buried in Westminster Abbey, a rare honor for a scientist of his era.",
            "His work on optics was published separately in a book titled Opticks.",
            "Newton also independently developed a method of calculus alongside Leibniz.",
            "This led to a long and bitter priority dispute between the two men.",
        ],
        error_sentence="In 1721, Newton personally traveled to the Moon aboard a wooden rocket ship he had engineered himself.",
        error_index=22,
    ),
    "curie": _doc(
        sentences=[
            "Marie Curie was a Polish and French physicist and chemist.",
            "She was born in Warsaw in 1867.",
            "Curie studied clandestinely at the Flying University in Warsaw.",
            "This secret institution admitted women barred from Polish universities.",
            "She later moved to Paris to continue her studies at the Sorbonne.",
            "There she met her future research partner and husband, Pierre Curie.",
            "Together they discovered the elements polonium and radium.",
            "Their work built on Henri Becquerel's earlier research on uranium rays.",
            "Marie Curie coined the term 'radioactivity' for this phenomenon.",
            "Isolating radium from pitchblende ore took years of painstaking work.",
            "This processing was carried out in a poorly equipped shed in Paris.",
            "In 1903, Marie Curie became the first woman to win a Nobel Prize.",
            "She shared the Physics prize with Pierre Curie and Henri Becquerel.",
            "Pierre Curie died in a street accident in Paris in 1906.",
            "Marie Curie took over his professorship at the Sorbonne after his death.",
            "She won a second Nobel Prize, in Chemistry, in 1911.",
            "This made her the first person to win Nobel Prizes in two sciences.",
            "She went on to found the Curie Institutes in Paris and Warsaw.",
            "During the First World War, Curie developed mobile radiography units.",
            "These units were nicknamed 'Little Curies' by French soldiers.",
            "They brought X-ray imaging to field hospitals near the front lines.",
            "Curie's notebooks remain radioactive to this day and are stored in lead-lined boxes.",
            "She died in 1934 from aplastic anemia linked to radiation exposure.",
            "Her daughter Irene Joliot-Curie also won a Nobel Prize in Chemistry.",
        ],
        error_sentence="Curie spent her final years working as a professional deep-sea diver for the French navy.",
        error_index=22,
    ),
    "turing": _doc(
        sentences=[
            "Alan Turing was a British mathematician and logician.",
            "He is considered a founding figure of theoretical computer science.",
            "Turing was born in London in 1912.",
            "He studied mathematics at King's College, Cambridge.",
            "He later moved to Princeton University for his doctoral studies.",
            "At Princeton, Turing studied under the logician Alonzo Church.",
            "He completed a PhD in mathematical logic there in 1938.",
            "Turing developed the concept of the universal computing machine.",
            "This concept later underpinned the design of modern computers.",
            "During the Second World War, Turing worked at Bletchley Park.",
            "He played a central role in breaking the German Enigma cipher.",
            "His work there significantly aided the Allied war effort.",
            "Turing designed the Bombe, an electromechanical codebreaking device.",
            "His wartime work remained classified for decades after the war.",
            "After the war, Turing worked at the National Physical Laboratory.",
            "He later moved to the University of Manchester.",
            "There he contributed to early stored-program computer designs.",
            "Turing proposed the Turing test as a criterion for machine intelligence.",
            "This test evaluates whether a machine's behavior is indistinguishable from a human's.",
            "In 1952, Turing was prosecuted under British indecency laws.",
            "This was due to his relationship with another man.",
            "He was given a choice between imprisonment and probation with treatment.",
            "Turing died in 1954, officially ruled a suicide by cyanide poisoning.",
            "He received a posthumous royal pardon from the British government in 2013.",
        ],
        error_sentence="In 1952, Turing was awarded the Nobel Prize in Physics for inventing the first working quantum computer.",
        error_index=22,
    ),
    "darwin": _doc(
        sentences=[
            "Charles Darwin was an English naturalist and biologist.",
            "He was born in Shrewsbury, England, in 1809.",
            "Darwin studied medicine at the University of Edinburgh.",
            "He found medicine distasteful and later switched to natural history.",
            "He then studied at Christ's College, Cambridge.",
            "In 1831, Darwin joined the voyage of HMS Beagle as a naturalist.",
            "The voyage lasted nearly five years and circled the globe.",
            "Darwin made extensive observations of wildlife in South America.",
            "His visit to the Galapagos Islands proved especially influential.",
            "There he observed variation among finches across different islands.",
            "After returning to England, Darwin spent years developing his theory.",
            "He corresponded extensively with other naturalists during this period.",
            "In 1858, Alfred Russel Wallace sent Darwin a similar theory independently.",
            "This prompted Darwin to publish his own work without further delay.",
            "In 1859, Darwin published On the Origin of Species.",
            "The book introduced the theory of evolution by natural selection.",
            "It proposed that species change over generations through selection pressures.",
            "The book was controversial but also highly influential in its time.",
            "Darwin later published The Descent of Man in 1871.",
            "That book applied evolutionary theory specifically to human origins.",
            "Darwin married his cousin, Emma Wedgwood, in 1839.",
            "The couple had ten children together, several of whom became scientists.",
            "Darwin suffered from chronic poor health for much of his adult life.",
            "He died in 1882 and is buried in Westminster Abbey.",
        ],
        error_sentence="Darwin personally bred a population of flying squirrels that could glide across the English Channel.",
        error_index=22,
    ),
    "einstein": _doc(
        sentences=[
            "Albert Einstein was a theoretical physicist born in Germany in 1879.",
            "He showed early talent in mathematics and physics as a child.",
            "Einstein studied at the Swiss Federal Polytechnic in Zurich.",
            "After graduating, he struggled for a time to find an academic post.",
            "He eventually took a position at the Swiss patent office in Bern.",
            "In 1905, Einstein published four groundbreaking papers.",
            "This period is now known as his 'miracle year.'",
            "One paper introduced the theory of special relativity.",
            "Another explained the photoelectric effect using light quanta.",
            "This photoelectric work later earned him the Nobel Prize in Physics.",
            "He won that Nobel Prize in 1921, not for relativity itself.",
            "In 1915, Einstein published his general theory of relativity.",
            "This theory redefined gravity as the curvature of spacetime.",
            "Its predictions were confirmed during a solar eclipse observation in 1919.",
            "That confirmation made Einstein famous worldwide almost overnight.",
            "Einstein held academic positions in Zurich, Prague, and Berlin.",
            "He emigrated to the United States in 1933 as the Nazis rose to power.",
            "He took a position at the Institute for Advanced Study in Princeton.",
            "Einstein signed a letter warning President Roosevelt about atomic weapons.",
            "He was not involved in the Manhattan Project itself.",
            "He later became an advocate for civil rights and nuclear disarmament.",
            "Einstein was offered the presidency of Israel in 1952 and declined it.",
            "He continued working on a unified field theory until his death.",
            "Einstein died in Princeton, New Jersey, in 1955.",
        ],
        error_sentence="Einstein served as the official in-house violin tuner for the Berlin Philharmonic Orchestra for a decade.",
        error_index=22,
    ),
    "lovelace": _doc(
        sentences=[
            "Ada Lovelace was an English mathematician and writer.",
            "She was born in London in 1815, the daughter of the poet Lord Byron.",
            "Her mother insisted on a rigorous education in mathematics and science.",
            "This was partly to steer Lovelace away from her father's reputation.",
            "As a teenager, Lovelace was tutored by the mathematician Mary Somerville.",
            "She was later introduced to the inventor Charles Babbage.",
            "Babbage had designed a mechanical general-purpose computer called the Analytical Engine.",
            "Lovelace became fascinated by the machine's potential uses.",
            "She translated an Italian article about the Analytical Engine into English.",
            "In her translation notes, she added extensive original commentary.",
            "Her notes included what is considered the first published computer algorithm.",
            "The algorithm was designed to compute Bernoulli numbers.",
            "She also speculated that such machines could manipulate more than numbers.",
            "This included the possibility of composing music or producing graphics.",
            "For this reason, some consider her a visionary of computer science.",
            "Lovelace married William King in 1835 and became Countess of Lovelace.",
            "The couple had three children together.",
            "Lovelace maintained a lifelong correspondence with Charles Babbage.",
            "She also studied under the mathematician Augustus De Morgan.",
            "Her health declined in her later years due to several illnesses.",
            "She died of uterine cancer in 1852 at the age of 36.",
            "She was buried next to her father, Lord Byron, at his request.",
            "Her contributions were largely overlooked for over a century.",
            "A programming language, Ada, was later named in her honor in 1980.",
        ],
        error_sentence="Lovelace personally piloted a hot air balloon across the Atlantic Ocean to demonstrate the Analytical Engine's navigation calculations.",
        error_index=22,
    ),
}


async def run_condition(text: str, chunk_on: bool) -> dict:
    provider = OpenAIProvider(api_key=API_KEY, model=PROVIDER_MODEL, base_url=BASE_URL)
    config = VarityConfig(
        depth=1,
        strategy="quick",
        max_claims=20,  # production default — no artificial cap this time
        chunk_threshold_tokens=200 if chunk_on else 10_000,
        chunk_size_tokens=150,
        chunk_overlap_tokens=20,
    )
    varity = Varity(provider=provider, config=config)
    result = await varity.acheck(text)
    await provider.close()
    return {
        "num_claims": len(result.claims),
        "num_flagged": len(result.flagged_claims),
        "claim_spans": [list(c.source_span) for c in result.claims],
        "flagged_spans": [list(c.source_span) for c in result.flagged_claims],
        "overall_confidence": round(result.overall_confidence, 3),
        "vss_score": round(result.vss_score, 3),
    }


def _overlaps(span: list[int], target: tuple[int, int]) -> bool:
    return span[0] < target[1] and span[1] > target[0]


async def main() -> None:
    out = []
    for name, doc in DOCS.items():
        print(f"=== {name} ===", flush=True)
        off = await run_condition(doc["text"], chunk_on=False)
        on = await run_condition(doc["text"], chunk_on=True)

        err = doc["error_span"]
        off_reached = any(_overlaps(s, err) for s in off["claim_spans"])
        off_flagged = any(_overlaps(s, err) for s in off["flagged_spans"])
        on_reached = any(_overlaps(s, err) for s in on["claim_spans"])
        on_flagged = any(_overlaps(s, err) for s in on["flagged_spans"])

        row = {
            "doc": name,
            "n_real_sentences": doc["n_real_sentences"],
            "error_char_span": list(err),
            "chunk_off": {**off, "error_reached": off_reached, "error_flagged": off_flagged},
            "chunk_on": {**on, "error_reached": on_reached, "error_flagged": on_flagged},
        }
        out.append(row)
        print(
            f"  off: claims={off['num_claims']:>2} reached={off_reached} flagged={off_flagged}  |  "
            f"on: claims={on['num_claims']:>2} reached={on_reached} flagged={on_flagged}",
            flush=True,
        )

    out_path = os.path.join(_HERE, "long_doc_study_results.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved results to {out_path}")


if __name__ == "__main__":
    asyncio.run(main())
