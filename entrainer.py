"""TP 6 • Younes Radouani • Ajustement supervisé de Qwen2.5 avec LoRA."""
import os, gc, random, json
from pathlib import Path
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoTokenizer, AutoModelForCausalLM

BASE = os.getenv("QWEN_SOURCE", "Qwen/Qwen2.5-1.5B-Instruct")
DATA = Path(os.getenv("TP_DATA", "."))
OUT = Path("resultats")
OUT.mkdir(exist_ok=True)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEV == "cuda" and not torch.cuda.is_bf16_supported() else torch.bfloat16
KEYS = ["category", "priorite", "bloquant"]
random.seed(42)
torch.manual_seed(42)

def lire(f):
    lignes = []
    for ligne in f.read_text(encoding="utf8").splitlines():
        if not ligne.strip():
            continue
        messages = json.loads(ligne)["messages"]
        assert [m["role"] for m in messages] == ["system", "user", "assistant"]
        cible = json.loads(messages[-1]["content"])
        if "categorie" in cible:
            cible = {"category": cible["categorie"], "priorite": cible["priorite"],
                     "bloquant": cible["bloquant"]}
        messages[0]["content"] = messages[0]["content"].replace("categorie (", "category (")
        assert set(cible)==set(KEYS) and isinstance(cible["bloquant"],bool)
        lignes.append((messages[:-1],cible))
    return lignes

def charger(dossier):
    return AutoModelForCausalLM.from_pretrained(dossier, dtype=DTYPE,
        low_cpu_mem_usage=True,attn_implementation="sdpa").to(DEV)

def formater(messages):
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

@torch.inference_mode()
def evaluer(model, nom):
    """Décodage glouton, références séparées des entrées, dénominateur fixe."""
    model.eval()
    tok.padding_side="left"
    batch=tok([formater(m) for m,y in validation],padding=True,
              add_special_tokens=False,return_tensors="pt").to(DEV)
    sortie=model.generate(**batch,do_sample=False,max_new_tokens=48,
                          pad_token_id=tok.pad_token_id,use_cache=True)
    reponses=tok.batch_decode(sortie[:,batch.input_ids.shape[1]:],skip_special_tokens=True)
    bilan=dict.fromkeys(["json_valide","schema","exact"]+KEYS,0)
    lignes=[]
    for i,(texte,(_,y)) in enumerate(zip(reponses,validation)):
        try:
            z=json.loads(texte)
            bilan["json_valide"]+=1
        except ValueError:
            z={}
        schema=(isinstance(z,dict) and set(z)==set(KEYS) and type(z["bloquant"]) is bool
                and z["priorite"] in ("haute","moyenne","basse")
                and z["category"] in ("developpement","bug","reunion","redaction",
                                       "analyse_donnees","administratif","support_client","autre"))
        bilan["schema"]+=int(schema)
        bilan["exact"]+=int(schema and z==y)
        for k in KEYS:
            bilan[k]+=int(isinstance(z,dict) and type(z.get(k)) is type(y[k]) and z.get(k)==y[k])
        lignes.append({"ligne":i+1,"sortie":texte,"attendu":y})
    (OUT/(nom+".json")).write_text(json.dumps(lignes,indent=2,ensure_ascii=False))
    print(nom,bilan,flush=True)
    return bilan

def exemple(m,y):
    prefixe=tok.encode(formater(m),add_special_tokens=False)
    rep=tok.encode(json.dumps(y,ensure_ascii=False),add_special_tokens=False)+[tok.eos_token_id]
    return prefixe+rep,[-100]*len(prefixe)+rep

def entrainer(base):
    # Adaptation des projections Q et V des huit derniers blocs pour limiter la mémoire.
    cfg=LoraConfig(task_type="CAUSAL_LM",r=8,lora_alpha=16,lora_dropout=0.05,
          target_modules=["q_proj","v_proj"],
          layers_to_transform=list(range(base.config.num_hidden_layers-8,base.config.num_hidden_layers)))
    model=get_peft_model(base,cfg)
    model.print_trainable_parameters()
    trainables=[p for p in model.parameters() if p.requires_grad]
    optim=torch.optim.AdamW(trainables,lr=0.0005)
    exemples=[exemple(m,y) for m,y in train]
    pertes=[]
    model.train()
    for e in range(3):
        random.shuffle(exemples)
        valeurs=[]
        for debut in range(0,len(exemples),4):
            lot=exemples[debut:debut+4]
            taille=max(len(x) for x,_ in lot)
            def pad(v,pad_id):
                return v+[pad_id]*(taille-len(v))
            ids=torch.tensor([pad(x,tok.pad_token_id) for x,y in lot],device=DEV)
            mask=torch.tensor([pad([1]*len(x),0) for x,y in lot],device=DEV)
            labels=torch.tensor([pad(y,-100) for x,y in lot],device=DEV)
            # Restreindre la projection vocabulaire aux positions portant une cible.
            pos=(labels[:,1:]!=-100).any(dim=0).nonzero().flatten()
            optim.zero_grad(set_to_none=True)
            scores=model(input_ids=ids,attention_mask=mask,use_cache=False,logits_to_keep=pos).logits
            perte=torch.nn.functional.cross_entropy(scores.float().flatten(0,1),
                        labels[:,pos+1].flatten(),ignore_index=-100)
            assert torch.isfinite(perte)
            perte.backward()
            torch.nn.utils.clip_grad_norm_(trainables,1.0)
            optim.step()
            valeurs.append(perte.item())
            print("Époque",e+1,"lot",debut//4+1,"perte",round(valeurs[-1],5),flush=True)
        pertes.append(sum(valeurs)/len(valeurs))
    model.save_pretrained(OUT/"adaptateur",safe_serialization=True)
    tok.save_pretrained(OUT/"adaptateur")
    return pertes

if __name__=="__main__":
    train=lire(DATA/"train.jsonl")
    f=DATA/"validation.jsonl"
    validation=lire(f if f.exists() else DATA/"val.jsonl")
    assert not ({m[-1]["content"] for m,y in train} & {m[-1]["content"] for m,y in validation})
    tok=AutoTokenizer.from_pretrained(BASE)
    print(len(train),len(validation),DEV,DTYPE,flush=True)
    base=charger(BASE)
    avant=evaluer(base,"base")
    pertes=entrainer(base)
    del base
    gc.collect()
    if DEV=="cuda": torch.cuda.empty_cache()
    adapte=PeftModel.from_pretrained(charger(BASE),OUT/"adaptateur")
    apres=evaluer(adapte,"lora")
    fusion=adapte.merge_and_unload(safe_merge=True)
    fusion.save_pretrained(OUT/"fusion",safe_serialization=True)
    tok.save_pretrained(OUT/"fusion")
    del adapte,fusion
    gc.collect()
    if DEV=="cuda": torch.cuda.empty_cache()
    controle=evaluer(charger(OUT/"fusion"),"fusion")
    bilan=dict(train=len(train),validation=len(validation),base=avant,lora=apres,
               fusion=controle,pertes=pertes)
    (OUT/"bilan.json").write_text(json.dumps(bilan,indent=2))
