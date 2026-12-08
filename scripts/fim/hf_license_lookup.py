import json, sys, urllib.request, urllib.error, time
repos = """nyu-mll/glue aps/super_glue facebook/anli stanfordnlp/snli rajpurkar/squad rajpurkar/squad_v2 allenai/quac ucinlp/drop
stanfordnlp/coqa google-research-datasets/nq_open mandarjoshi/trivia_qa Rowan/hellaswag allenai/winogrande allenai/cosmos_qa
fancyzhx/ag_news fancyzhx/yelp_polarity stanfordnlp/imdb stanfordnlp/sentiment140 google-research-datasets/paws CogComp/trec
google/boolq allenai/openbookqa allenai/ai2_arc cimec/lambada EdinburghNLP/xsum abisee/cnn_dailymail Harvard/gigaword lil-lab/newsroom
alexfabbri/multi_news Samsung/samsum Yale-LILY/aeslc GEM/dart GEM/e2e_nlg GEM/common_gen GEM/web_nlg GEM/wiki_lingua wmt/wmt16 wmt/wmt14
deepmind/math_dataset community-datasets/definite_pronoun_resolution ybisk/piqa allenai/unified_qa LSDSem/story_cloze
para_crawl opinion_abstracts allenai/qasc DataProvenanceInitiative/flan2021_submix_original""".split()
out = {}
for r in repos:
    try:
        req = urllib.request.Request(f"https://huggingface.co/api/datasets/{r}", headers={"User-Agent": "aeh-fim-license-lookup"})
        d = json.load(urllib.request.urlopen(req, timeout=30))
        cd = d.get("cardData") or {}
        out[r] = {"resolved_id": d.get("id"), "sha": d.get("sha"), "license": cd.get("license"),
                  "license_name": cd.get("license_name"), "gated": d.get("gated"), "lastModified": d.get("lastModified"),
                  "license_tags": [t for t in d.get("tags", []) if t.startswith("license:")]}
    except urllib.error.HTTPError as e:
        out[r] = {"error": f"HTTP {e.code}"}
    except Exception as e:
        out[r] = {"error": repr(e)[:100]}
    time.sleep(0.15)
out["_retrieved_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
json.dump(out, open("hf_license_lookup.json", "w"), indent=1)
for k, v in out.items(): print(k, "|", json.dumps(v) if isinstance(v, dict) else v)
