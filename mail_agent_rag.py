#!/usr/bin/env python3
"""
mail_agent_rag.py

RAG mail agent with multi-backend generation:
  1) Groq (if GROQ_API_KEY present)
  2) Hugging Face Inference (if HF_API_KEY present)
  3) OpenAI (if OPENAI_API_KEY present)
  4) Local transformers (distilgpt2) fallback

Features:
- Local embeddings with sentence-transformers
- FAISS (if installed) or sklearn NearestNeighbors fallback
- Robust Gmail Primary-only retrieval and reply
- CLI: index | query | run-mail | daemon
"""

from __future__ import annotations
import os
import sys
import time
import json
import re
import email
import imaplib
import smtplib
import traceback
from pathlib import Path
from typing import List, Dict, Tuple, Any
from email.message import EmailMessage
from email.header import decode_header, make_header

# Core libs
try:
    import numpy as np
    from dotenv import load_dotenv
    from tqdm import tqdm
except Exception:
    print("Missing core dependencies. Run: pip install numpy python-dotenv tqdm")
    raise

# Optional libs and fallbacks
try:
    from sentence_transformers import SentenceTransformer
except Exception:
    SentenceTransformer = None

USE_FAISS = False
try:
    import faiss
    USE_FAISS = True
except Exception:
    faiss = None

try:
    from sklearn.neighbors import NearestNeighbors
    import joblib
except Exception:
    NearestNeighbors = None
    joblib = None

# Hugging Face Inference client (optional)
try:
    from huggingface_hub import InferenceClient
except Exception:
    InferenceClient = None

# Groq SDK (optional)
try:
    from groq import Groq
except Exception:
    Groq = None

# OpenAI (optional)
try:
    import openai
except Exception:
    openai = None

# Local transformers fallback
try:
    from transformers import pipeline
except Exception:
    pipeline = None

load_dotenv()

# ---------------- Config ----------------
GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
GROQ_MODEL = os.environ.get("GROQ_MODEL", "llama3-8b-8192")

HF_API_KEY = os.environ.get("HF_API_KEY")
HF_MODEL = os.environ.get("HF_MODEL", "google/flan-t5-large")

OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
OPENAI_MODEL = os.environ.get("OPENAI_MODEL", "gpt-3.5-turbo")

FAISS_INDEX_PATH = os.environ.get("FAISS_INDEX_PATH", "faiss.index")
META_PATH = os.environ.get("META_PATH", "meta.json")
SKLEARN_INDEX_PATH = os.environ.get("SKLEARN_INDEX_PATH", "sklearn_index.pkl")

TOP_K = int(os.environ.get("RAG_TOP_K", "4"))
MAX_CHUNK_CHARS = int(os.environ.get("MAX_CHUNK_CHARS", "1200"))

# IMAP / SMTP
IMAP_HOST = os.environ.get("IMAP_HOST")
IMAP_PORT = int(os.environ.get("IMAP_PORT", "993"))
IMAP_USER = os.environ.get("IMAP_USER")
IMAP_PASS = os.environ.get("IMAP_PASS")
SMTP_HOST = os.environ.get("SMTP_HOST")
SMTP_PORT = int(os.environ.get("SMTP_PORT", "587"))
SMTP_USER = os.environ.get("SMTP_USER")
SMTP_PASS = os.environ.get("SMTP_PASS")

FROM_NAME = os.environ.get("FROM_NAME", "Mail Agent")
MAIL_POLL_INTERVAL = int(os.environ.get("MAIL_POLL_INTERVAL", os.environ.get("POLL_INTERVAL_SEC", "30")))
MAIL_PROCESS_LIMIT = int(os.environ.get("MAIL_PROCESS_LIMIT", "10"))

# ---------------- Utilities: corpus + chunking ----------------
def chunk_text(text: str, max_chars: int = MAX_CHUNK_CHARS) -> List[str]:
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks: List[str] = []
    cur = ""
    for p in paragraphs:
        if len(cur) + len(p) + 2 <= max_chars:
            cur = (cur + "\n\n" + p).strip()
        else:
            if cur:
                chunks.append(cur)
            if len(p) <= max_chars:
                cur = p
            else:
                start = 0
                while start < len(p):
                    end = min(len(p), start + max_chars)
                    chunks.append(p[start:end])
                    start = end
                cur = ""
    if cur:
        chunks.append(cur)
    return chunks

def collect_corpus_texts(folder: str = "corpus") -> Tuple[List[str], List[Dict[str, Any]]]:
    p = Path(folder)
    texts: List[str] = []
    metas: List[Dict[str, Any]] = []
    if not p.exists():
        print(f"Corpus folder '{folder}' not found.")
        return texts, metas
    for f in p.rglob("*"):
        if f.is_file():
            ext = f.suffix.lower()
            if ext in [".md", ".txt", ".py", ".java", ".json", ".xml", ".html", ".htm", ".sql", ".log"]:
                try:
                    raw = f.read_text(errors="ignore")
                except Exception:
                    continue
                chunks = chunk_text(raw)
                for i, c in enumerate(chunks):
                    texts.append(c)
                    metas.append({"source": str(f), "chunk_id": i, "title": f.name})
    return texts, metas

# ---------------- Embeddings ----------------
_S2_MODEL = None
def _get_s2_model():
    global _S2_MODEL
    if _S2_MODEL is None:
        if SentenceTransformer is None:
            raise RuntimeError("sentence-transformers not installed. pip install sentence-transformers")
        _S2_MODEL = SentenceTransformer("all-MiniLM-L6-v2")
    return _S2_MODEL

def embed_texts(texts: List[str], batch_size: int = 32) -> List[List[float]]:
    if not texts:
        return []
    model = _get_s2_model()
    embeddings: List[List[float]] = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        embs = model.encode(batch, convert_to_numpy=True, show_progress_bar=True)
        embeddings.extend(embs.tolist())
    return embeddings

def _embed_query(text: str):
    model = _get_s2_model()
    emb = model.encode([text], convert_to_numpy=True)[0].astype("float32")
    if USE_FAISS and faiss is not None:
        try:
            faiss.normalize_L2(emb.reshape(1, -1))
        except Exception:
            pass
    return emb

# ---------------- Index building ----------------
def build_index(texts: List[str], metas: List[Dict[str,Any]],
                index_path: str = FAISS_INDEX_PATH, meta_path: str = META_PATH):
    if not texts:
        raise ValueError("No texts to index")
    print(f"Embedding {len(texts)} chunks...")
    embeddings = embed_texts(texts)
    xb = np.array(embeddings).astype("float32")
    if USE_FAISS and faiss is not None:
        try:
            faiss.normalize_L2(xb)
            dim = xb.shape[1]
            index = faiss.IndexFlatIP(dim)
            index.add(xb)
            faiss.write_index(index, index_path)
            print(f"FAISS index saved -> {index_path}")
        except Exception as e:
            print("FAISS indexing failed, falling back to sklearn:", e)
            _build_sklearn_index(xb)
    else:
        _build_sklearn_index(xb)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metas, f, indent=2)
    print(f"Metadata saved -> {meta_path}")

def _build_sklearn_index(xb: np.ndarray):
    if NearestNeighbors is None or joblib is None:
        raise RuntimeError("scikit-learn or joblib not installed. pip install scikit-learn joblib")
    n_neighbors = min(max(TOP_K, 50), xb.shape[0])
    nn = NearestNeighbors(n_neighbors=n_neighbors, algorithm='auto', metric='cosine')
    nn.fit(xb)
    joblib.dump(nn, SKLEARN_INDEX_PATH)
    print(f"Sklearn NN index saved -> {SKLEARN_INDEX_PATH}")

def _load_index_and_meta(index_path: str = FAISS_INDEX_PATH, meta_path: str = META_PATH):
    if not Path(meta_path).exists():
        raise FileNotFoundError("Missing metadata. Run index first.")
    with open(meta_path, "r", encoding="utf-8") as f:
        metas = json.load(f)
    if USE_FAISS and faiss is not None and Path(index_path).exists():
        idx = faiss.read_index(index_path)
        return idx, metas
    else:
        if not Path(SKLEARN_INDEX_PATH).exists():
            raise FileNotFoundError("Sklearn index not found. Run index first.")
        nn = joblib.load(SKLEARN_INDEX_PATH)
        return nn, metas

# ---------------- Retrieval ----------------
def retrieve_passages(query: str, top_k: int = TOP_K) -> List[Dict[str,Any]]:
    idx_or_nn, metas = _load_index_and_meta()
    q_emb = _embed_query(query).reshape(1, -1)
    results: List[Dict[str,Any]] = []
    if USE_FAISS and faiss is not None and hasattr(idx_or_nn, "search"):
        D, I = idx_or_nn.search(q_emb, top_k)
        for score, i in zip(D[0], I[0]):
            if i < 0 or i >= len(metas): continue
            meta = metas[i]
            try:
                raw = Path(meta.get("source")).read_text(errors="ignore")
                chunks = chunk_text(raw)
                text = chunks[meta.get("chunk_id", 0)] if meta.get("chunk_id", 0) < len(chunks) else ""
            except Exception:
                text = meta.get("text", "")
            results.append({"score": float(score), "text": text, "meta": meta})
    else:
        nn = idx_or_nn
        dist, I = nn.kneighbors(q_emb, n_neighbors=min(top_k, nn.n_neighbors))
        for score_dist, i in zip(dist[0], I[0]):
            if i < 0 or i >= len(metas): continue
            similarity = 1.0 - float(score_dist)
            meta = metas[i]
            try:
                raw = Path(meta.get("source")).read_text(errors="ignore")
                chunks = chunk_text(raw)
                text = chunks[meta.get("chunk_id", 0)] if meta.get("chunk_id", 0) < len(chunks) else ""
            except Exception:
                text = meta.get("text", "")
            results.append({"score": float(similarity), "text": text, "meta": meta})
    return results

# ---------------- Generation backends ----------------
def _gen_with_groq(prompt: str, max_tokens=512, temperature=0.7) -> Tuple[bool, str]:
    if not GROQ_API_KEY or Groq is None:
        return False, "(Groq not configured)"
    try:
        client = Groq(api_key=GROQ_API_KEY)
        # Generic chat call attempt — Groq SDK shapes vary so be defensive
        try:
            resp = client.chat.completions.create(
                model=GROQ_MODEL,
                messages=[{"role":"user","content":prompt}],
                max_tokens=max_tokens,
                temperature=temperature,
            )
            # attempt to extract content from common shapes
            if isinstance(resp, dict):
                # newer wrappers may return dict with 'choices'
                choices = resp.get("choices") or []
                if choices:
                    c = choices[0]
                    if isinstance(c, dict):
                        return True, c.get("message", {}).get("content") or c.get("text") or str(c)
                    return True, str(c)
            # if object with attributes
            if hasattr(resp, "choices"):
                try:
                    return True, resp.choices[0].message.content
                except Exception:
                    return True, str(resp)
            return True, str(resp)
        except Exception:
            # fallback to generic completions endpoint if available
            try:
                resp = client.completions.create(model=GROQ_MODEL, prompt=prompt, max_tokens=max_tokens, temperature=temperature)
                if isinstance(resp, dict):
                    return True, resp.get("text") or json.dumps(resp)
                return True, str(resp)
            except Exception as e:
                return False, f"Groq call failed: {e}"
    except Exception as e:
        return False, f"Groq client init failed: {e}"

def _gen_with_hf(prompt: str, max_tokens=512, temperature=0.7) -> Tuple[bool, str]:
    if not HF_API_KEY or InferenceClient is None:
        return False, "(HF not configured)"
    try:
        client = InferenceClient(model=HF_MODEL, token=HF_API_KEY)
    except Exception as e:
        return False, f"HF client init failed: {e}"
    # Try text_generation
    try:
        resp = client.text_generation(prompt, max_new_tokens=max_tokens, temperature=temperature, do_sample=True)
        if isinstance(resp, str):
            return True, resp
        if isinstance(resp, dict):
            return True, (resp.get("generated_text") or resp.get("text") or str(resp))
        if isinstance(resp, list) and resp:
            first = resp[0]
            if isinstance(first, dict):
                return True, (first.get("generated_text") or first.get("text") or str(first))
            return True, str(first)
        return True, str(resp)
    except Exception as e_text:
        # try chat path
        try:
            if hasattr(client, "chat") and hasattr(client.chat, "completions") and hasattr(client.chat.completions, "create"):
                messages = [{"role":"system","content":"You are a helpful assistant."},{"role":"user","content":prompt}]
                cresp = client.chat.completions.create(model=HF_MODEL, messages=messages, max_tokens=max_tokens, temperature=temperature)
                try:
                    return True, cresp.choices[0].message.content
                except Exception:
                    if isinstance(cresp, dict):
                        choices = cresp.get("choices") or []
                        if choices:
                            c = choices[0]
                            return True, (c.get("message",{}).get("content") or c.get("text") or str(c))
                    return True, str(cresp)
        except Exception:
            pass
        return False, f"HF generation failed: {e_text}"

def _gen_with_openai(prompt: str, max_tokens=512, temperature=0.7) -> Tuple[bool, str]:
    if not OPENAI_API_KEY or openai is None:
        return False, "(OpenAI not configured)"
    try:
        openai.api_key = OPENAI_API_KEY
        resp = openai.ChatCompletion.create(
            model=OPENAI_MODEL,
            messages=[{"role":"user","content":prompt}],
            max_tokens=max_tokens,
            temperature=temperature,
        )
        return True, resp['choices'][0]['message']['content'].strip()
    except Exception as e:
        return False, f"OpenAI failed: {e}"

def _gen_with_local_transformers(prompt: str, max_tokens=150) -> Tuple[bool, str]:
    if pipeline is None:
        return False, "(transformers not installed)"
    try:
        gen = pipeline("text-generation", model="distilgpt2")
        out = gen(prompt, max_new_tokens=max_tokens, do_sample=False)
        if isinstance(out, list) and out:
            first = out[0]
            if isinstance(first, dict):
                return True, first.get("generated_text", "").strip()
            return True, str(first)
        return False, "Local generation returned empty"
    except Exception as e:
        return False, f"Local generation failed: {e}"

# ---------------- RAG answer (tries multiple backends) ----------------
def rag_answer(query: str, max_tokens: int = 512, temperature: float = 0.7) -> Tuple[bool, str]:
    try:
        passages = retrieve_passages(query)
    except Exception as e:
        return False, f"RAG retrieval failed: {e}"

    if not passages:
        return False, "No relevant passages found in the indexed corpus."

    context = "\n\n---\n\n".join(p["text"] for p in passages[:TOP_K])
    user_prompt = f"Context:\n{context}\n\nQuestion: {query}\n\nAnswer:"

    # 1) Groq
    ok, out = _gen_with_groq(user_prompt, max_tokens=max_tokens, temperature=temperature)
    if ok:
        return True, out

    # 2) HF
    ok, out = _gen_with_hf(user_prompt, max_tokens=max_tokens, temperature=temperature)
    if ok:
        return True, out

    # 3) OpenAI
    ok, out = _gen_with_openai(user_prompt, max_tokens=max_tokens, temperature=temperature)
    if ok:
        return True, out

    # 4) Local transformers
    ok, out = _gen_with_local_transformers(user_prompt, max_tokens=min(150, max_tokens))
    if ok:
        return True, out

    # Fallback: return context excerpt + last error
    excerpt = "\n\n".join(p["text"] for p in passages[:2])
    return True, f"(All generation backends failed or not configured: {out})\n\nRelevant info:\n\n{excerpt}"

# ---------------- Email helpers ----------------
def _decode_mime_words(s: bytes|str) -> str:
    if isinstance(s, bytes):
        try:
            s = s.decode("utf-8")
        except Exception:
            s = s.decode("latin1", errors="ignore")
    return str(make_header(decode_header(s)))

def extract_text_from_email(msg: email.message.Message) -> str:
    text_parts: List[str] = []
    if msg.is_multipart():
        for part in msg.walk():
            ctype = part.get_content_type()
            disp = str(part.get("Content-Disposition") or "")
            if ctype == "text/plain" and "attachment" not in disp:
                payload = part.get_payload(decode=True)
                if payload:
                    text_parts.append(payload.decode(part.get_content_charset("utf-8"), errors="ignore"))
                break
        else:
            for part in msg.walk():
                if part.get_content_type() == "text/html" and "attachment" not in (part.get("Content-Disposition") or ""):
                    payload = part.get_payload(decode=True)
                    if payload:
                        html = payload.decode(part.get_content_charset("utf-8"), errors="ignore")
                        text = re.sub("<[^<]+?>", "", html)
                        text_parts.append(text)
                        break
    else:
        payload = msg.get_payload(decode=True)
        if payload:
            text_parts.append(payload.decode(msg.get_content_charset("utf-8"), errors="ignore"))
    return "\n\n".join(text_parts).strip()

def send_email_reply(to_addr: str, subject: str, body: str, in_reply_to: str|None = None):
    msg = EmailMessage()
    msg["From"] = f"{FROM_NAME} <{SMTP_USER}>"
    msg["To"] = to_addr
    msg["Subject"] = subject
    if in_reply_to:
        msg["In-Reply-To"] = in_reply_to
    msg.set_content(body)
    with smtplib.SMTP(SMTP_HOST, SMTP_PORT, timeout=30) as s:
        s.starttls()
        s.login(SMTP_USER, SMTP_PASS)
        s.send_message(msg)

# ---------------- Primary-only mail processor ----------------
def process_unseen_mail_once():
    try:
        meta_exists = Path(META_PATH).exists()
        idx_exists = Path(SKLEARN_INDEX_PATH).exists() or Path(FAISS_INDEX_PATH).exists()
    except Exception:
        meta_exists = idx_exists = False

    if not meta_exists or not idx_exists:
        print("Index or metadata missing. Run: python mail_agent_rag.py index")
        return

    if not all([IMAP_HOST, IMAP_USER, IMAP_PASS, SMTP_HOST, SMTP_USER, SMTP_PASS]):
        print("Missing IMAP/SMTP credentials.")
        return

    try:
        M = imaplib.IMAP4_SSL(IMAP_HOST, IMAP_PORT)
        M.login(IMAP_USER, IMAP_PASS)
        M.select("INBOX")

        # Try X-GM-RAW multiple variants, fallback to UNSEEN then filter labels
        def try_search(*args):
            try:
                typ, data = M.search(*args)
                if typ == "OK":
                    return data[0].split() if data and data[0] else []
                else:
                    return None
            except Exception:
                return None

        gm_raw_queries = [
            (None, 'X-GM-RAW', 'category:primary is:unread newer_than:1d'),
            (None, 'X-GM-RAW', '"category:primary is:unread newer_than:1d"'),
            ('UTF-8', 'X-GM-RAW', 'category:primary is:unread newer_than:1d'),
            (None, 'X-GM-RAW', 'category:primary is:unread'),
            (None, 'X-GM-RAW', '"category:primary is:unread"'),
        ]

        uids = None
        for args in gm_raw_queries:
            uids = try_search(*args)
            if uids is not None:
                break

        fallback_used = False
        if uids is None:
            fallback_used = True
            typ, data = M.search(None, 'UNSEEN')
            if typ != "OK":
                print("IMAP search failed:", typ)
                M.logout()
                return
            uids = data[0].split()

        if not uids:
            print("No unread Primary messages found.")
            M.logout()
            return

        final_uids = []
        if fallback_used:
            skip_labels = {"\\Social", "\\Promotions", "\\Updates", "\\Forums", "Social", "Promotions", "Updates", "Forums"}
            for uid in uids:
                try:
                    typ, lbl_data = M.fetch(uid, "(X-GM-LABELS)")
                    if typ != "OK" or not lbl_data:
                        final_uids.append(uid)
                        continue
                    raw = lbl_data[0][0].decode(errors="ignore") if isinstance(lbl_data[0][0], (bytes, bytearray)) else str(lbl_data[0][0])
                    m = re.search(r'X-GM-LABELS \((.*)\)', raw)
                    labels = []
                    if m:
                        inside = m.group(1)
                        parts = re.findall(r'\"[^\"]+\"|\\\S+|\S+', inside)
                        labels = [p.strip('"') for p in parts]
                    if any(lbl in skip_labels for lbl in labels):
                        continue
                    final_uids.append(uid)
                except Exception:
                    final_uids.append(uid)
        else:
            final_uids = uids

        if not final_uids:
            print("No unread Primary messages after filtering.")
            M.logout()
            return

        print(f"Processing up to {MAIL_PROCESS_LIMIT} message(s) from Primary tab.")
        for uid in final_uids[:MAIL_PROCESS_LIMIT]:
            try:
                typ, msg_data = M.fetch(uid, "(RFC822)")
                if typ != "OK":
                    print("Failed to fetch", uid)
                    continue
                raw = msg_data[0][1]
                parsed = email.message_from_bytes(raw)
                subject = _decode_mime_words(parsed.get("Subject", ""))
                from_addr = email.utils.parseaddr(parsed.get("From", ""))[1]
                in_reply_to = parsed.get("Message-ID")
                body_text = extract_text_from_email(parsed)
                print(f"Processing mail from {from_addr} subject='{subject}'")
                query_text = subject + "\n\n" + body_text
                ok, answer = rag_answer(query_text)
                if not ok:
                    print("RAG error, skipping reply:", answer)
                    M.store(uid, "+FLAGS", "\\Seen")
                    continue
                reply_body = answer
                reply_subject = f"Re: {subject}" if subject else "Re: your message"
                send_email_reply(to_addr=from_addr, subject=reply_subject, body=reply_body, in_reply_to=in_reply_to)
                M.store(uid, "+FLAGS", "\\Seen")
                print(f"Replied to {from_addr}")
            except Exception as e:
                print("Error processing message:", e)
                traceback.print_exc()

        M.logout()
    except Exception as e:
        print("Mail processing error:", e)
        traceback.print_exc()

# ---------------- CLI ----------------
def cmd_index(corpus_folder: str = "corpus"):
    texts, metas = collect_corpus_texts(corpus_folder)
    if not texts:
        print("No documents found in corpus.")
        return
    build_index(texts, metas)

def cmd_query(query: str):
    ok, ans = rag_answer(query)
    if not ok:
        print("ERROR:", ans)
    else:
        print("---- RAG Answer ----")
        print(ans)

def cmd_run_mail_once():
    process_unseen_mail_once()

def cmd_daemon():
    print(f"Starting mail daemon (poll every {MAIL_POLL_INTERVAL}s). Ctrl-C to stop.")
    try:
        while True:
            process_unseen_mail_once()
            time.sleep(MAIL_POLL_INTERVAL)
    except KeyboardInterrupt:
        print("Daemon stopped by user.")

def print_help():
    print("Usage: python mail_agent_rag.py [index|query|run-mail|daemon]")
    print("Ensure environment variables are set for IMAP/SMTP and any generation backends you want to use (GROQ_API_KEY, HF_API_KEY, OPENAI_API_KEY).")

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print_help()
        sys.exit(1)
    cmd = sys.argv[1].lower()
    if cmd == "index":
        corpus = sys.argv[2] if len(sys.argv) > 2 else "corpus"
        cmd_index(corpus)
    elif cmd == "query":
        if len(sys.argv) < 3:
            print("Provide a query string.")
            sys.exit(1)
        cmd_query(" ".join(sys.argv[2:]))
    elif cmd == "run-mail":
        cmd_run_mail_once()
    elif cmd == "daemon":
        cmd_daemon()
    else:
        print_help()
