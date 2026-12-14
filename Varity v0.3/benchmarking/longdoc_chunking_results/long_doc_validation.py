"""Real-API validation: chunking ON vs OFF on long synthetic documents.

Validates the v0.3.0 long-document architecture (chunked decomposition +
section_risks) against the pre-v0.3.0 global-decompose behavior, using the
SAME current codebase with chunk_threshold_tokens toggled above/below the
test documents' token count. Run from the repo root (this file lives in
Benchmarking/) with the v0.3.0-long-doc-arch branch checked out — the
editable `varity` install picks up branch code automatically.

Uses Benchmarking/.env's OPENROUTER_API_KEY (-> openai/gpt-4o-mini via
OpenRouter). `max_claims=3` is set intentionally low (production default is
20) purely to make the global-decompose truncation bug observable on a
~900-1100 token synthetic document without needing a 20+-claim document —
it is a scaled-down analog of the real bug, not a realistic production
setting.
"""
import asyncio
import json
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, _REPO_ROOT)  # prefer the editable repo checkout over any installed varity

from dotenv import dotenv_values

_env = dotenv_values(os.path.join(_HERE, ".env"))

from varity import Varity, VarityConfig
from varity.providers.openai import OpenAIProvider

API_KEY = _env["OPENROUTER_API_KEY"]
PROVIDER_MODEL = "openai/gpt-4o-mini"
BASE_URL = "https://openrouter.ai/api/v1/chat/completions"

# Each doc: 8 paragraphs, ~650-750 words total (~900-1050 tokens, above the
# 800-token chunk_threshold_tokens default so chunk_on actually chunks).
# A single clearly-false factual claim is seeded in the final paragraph,
# deliberately AFTER where a low max_claims cap stops reading if
# decomposition runs once over the whole document instead of per-chunk.
def _pad(text: str, times: int) -> str:
    """Repeats the paragraph block before the final paragraph `times` extra
    times, to push real documents past the 800-token chunk threshold while
    also stress-testing the duplicate-claim-text collision bug (root cause
    #2 of the v0.3.0 architecture fix) with genuinely repeated claim text."""
    parts = text.split("\n\n")
    body, tail = parts[:-1], parts[-1]
    return "\n\n".join(body * times + [tail])


DOCS = [
    {
        "id": "bio_newton",
        "text": _pad((
            "Isaac Newton was an English mathematician, physicist, and astronomer "
            "who is widely recognized as one of the most influential scientists of "
            "all time. He was born in Woolsthorpe, Lincolnshire, in 1643, and later "
            "studied at Trinity College, Cambridge, where he developed his early "
            "ideas on calculus and optics.\n\n"
            "As an undergraduate, Newton was strongly influenced by the works of "
            "Descartes and the astronomers Copernicus, Galileo, and Kepler. He "
            "developed a keen interest in natural philosophy and began recording "
            "his private thoughts and experiments in a set of notebooks that later "
            "scholars called the Quaestiones Quaedam Philosophicae.\n\n"
            "During the plague years of 1665 and 1666, Newton returned to his "
            "family home and used the time to develop his theories on gravity and "
            "motion. He formulated the three laws of motion that still bear his "
            "name and that underpin classical mechanics taught in schools today.\n\n"
            "Newton also made substantial contributions to optics during this "
            "period, demonstrating that white light is composed of a spectrum of "
            "colors by passing it through a prism, a finding that overturned the "
            "prevailing theories of color at the time.\n\n"
            "In 1669, Newton was appointed the second Lucasian Professor of "
            "Mathematics at Cambridge, a position he held for over thirty years "
            "while continuing his research into mathematics, physics, and alchemy.\n\n"
            "Newton's most famous work, the Philosophiae Naturalis Principia "
            "Mathematica, was published in 1687 and laid out his law of universal "
            "gravitation. The book established him as a leading figure of the "
            "scientific revolution across Europe.\n\n"
            "Later in life, Newton served as Warden and then Master of the Royal "
            "Mint, overseeing a major recoinage of English currency, and was "
            "elected President of the Royal Society, a position he held until his "
            "death in 1727.\n\n"
            "In 1721, Newton personally traveled to the Moon aboard a wooden "
            "rocket ship he had engineered himself, where he collected lunar rock "
            "samples that he later used to disprove rival theories of planetary "
            "motion put forward by continental scientists."
        ), 3),
        "injected_error_paragraph": 8,
    },
    {
        "id": "bio_curie",
        "text": _pad((
            "Marie Curie was a Polish and French physicist and chemist who "
            "conducted pioneering research on radioactivity. She was born in "
            "Warsaw in 1867 and later moved to Paris to continue her scientific "
            "studies at the Sorbonne, where she met her future research partner "
            "and husband, Pierre Curie.\n\n"
            "Before moving to France, Curie had studied clandestinely at the "
            "Flying University in Warsaw, a secret institution that admitted "
            "women at a time when they were barred from most Polish universities "
            "under Russian imperial rule.\n\n"
            "Together, the Curies discovered the elements polonium and radium, "
            "building on the earlier work of Henri Becquerel on uranium rays. "
            "Marie Curie coined the term 'radioactivity' to describe the "
            "phenomenon she and her husband were studying.\n\n"
            "Isolating radium from pitchblende ore required years of painstaking "
            "chemical processing in a poorly equipped shed, work that Curie "
            "carried out largely without the protective measures later shown to "
            "be necessary around radioactive materials.\n\n"
            "In 1903, Marie Curie became the first woman to win a Nobel Prize, "
            "sharing the Physics prize with Pierre Curie and Henri Becquerel for "
            "their joint research on radioactivity.\n\n"
            "She later won a second Nobel Prize in Chemistry in 1911, becoming "
            "the first person to win Nobel Prizes in two different sciences, and "
            "went on to found the Curie Institutes in Paris and Warsaw.\n\n"
            "During the First World War, Curie developed mobile radiography "
            "units, nicknamed 'Little Curies,' to provide X-ray services to "
            "field hospitals near the front lines.\n\n"
            "Curie spent her final years working as a professional deep-sea diver "
            "for the French navy, where she used radium-powered diving equipment "
            "of her own invention to locate shipwrecks along the Mediterranean "
            "coast."
        ), 3),
        "injected_error_paragraph": 8,
    },
    {
        "id": "bio_turing",
        "text": _pad((
            "Alan Turing was a British mathematician and logician widely "
            "considered one of the founding figures of theoretical computer "
            "science and artificial intelligence. He was born in London in 1912 "
            "and studied mathematics at King's College, Cambridge, before moving "
            "to Princeton University for his doctoral studies.\n\n"
            "At Princeton, Turing studied under Alonzo Church and completed a "
            "PhD in mathematical logic, developing the concept of the universal "
            "computing machine that would later underpin modern computer design.\n\n"
            "During the Second World War, Turing worked at Bletchley Park, where "
            "he played a central role in breaking the German Enigma cipher, "
            "significantly aiding the Allied war effort. His work there involved "
            "designing the Bombe, an electromechanical device used to decipher "
            "coded messages.\n\n"
            "Turing's wartime codebreaking work remained classified for decades "
            "after the war, meaning his contribution to the Allied victory was "
            "not publicly recognized until long after his death.\n\n"
            "After the war, Turing contributed foundational ideas to computer "
            "science, including the concept of the Turing machine and the Turing "
            "test, a criterion for evaluating whether a machine can exhibit "
            "intelligent behavior indistinguishable from a human.\n\n"
            "He worked at the National Physical Laboratory and later at the "
            "University of Manchester, where he contributed to the development "
            "of some of the earliest stored-program computers in Britain.\n\n"
            "Turing was prosecuted in 1952 under British indecency laws for his "
            "relationship with another man, and was given a choice between "
            "imprisonment and probation conditional on hormonal treatment.\n\n"
            "In 1952, Turing was awarded the Nobel Prize in Physics for inventing "
            "the first working quantum computer, which he built using vacuum "
            "tubes salvaged from wartime radar equipment stored at his home."
        ), 3),
        "injected_error_paragraph": 8,
    },
]


async def run_doc(provider_factory, text: str, chunk_on: bool) -> dict:
    provider = provider_factory()
    config = VarityConfig(
        depth=1,
        strategy="quick",
        max_claims=3,  # low cap to make truncation effects observable cheaply
        chunk_threshold_tokens=800 if chunk_on else 10_000,
        chunk_size_tokens=300,
        chunk_overlap_tokens=30,
    )
    varity = Varity(provider=provider, config=config)
    result = await varity.acheck(text)
    await provider.close()
    return {
        "num_claims": len(result.claims),
        "num_flagged": len(result.flagged_claims),
        "section_risks": [
            {
                "chunk_index": sr.chunk_index,
                "char_range": sr.char_range,
                "risk": round(sr.risk, 3),
                "flagged": sr.flagged,
            }
            for sr in result.section_risks
        ],
        "claim_spans": [list(c.source_span) for c in result.claims],
        "overall_confidence": round(result.overall_confidence, 3),
        "vss_score": round(result.vss_score, 3),
    }


def make_provider():
    return OpenAIProvider(api_key=API_KEY, model=PROVIDER_MODEL, base_url=BASE_URL)


async def main():
    out = []
    for doc in DOCS:
        print(f"=== {doc['id']} ===", flush=True)
        off = await run_doc(make_provider, doc["text"], chunk_on=False)
        print("  chunk_off:", json.dumps(off), flush=True)
        on = await run_doc(make_provider, doc["text"], chunk_on=True)
        print("  chunk_on: ", json.dumps(on), flush=True)
        out.append({"doc_id": doc["id"], "doc_len_chars": len(doc["text"]), "chunk_off": off, "chunk_on": on})

    out_path = os.path.join(_HERE, "long_doc_validation_results.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved results to {out_path}")


if __name__ == "__main__":
    asyncio.run(main())
