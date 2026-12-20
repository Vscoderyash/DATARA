"""DATARA Brain 2.0: deterministic, zero-cost knowledge ranking and readiness metrics.

This module does not train or call a foundation model. It improves retrieval using
record quality, lexical relevance, freshness, and explicitly submitted feedback.
"""
import re
import math
from datetime import datetime, timezone
from fastapi import Header, HTTPException, Query


def terms(text):
    stopwords = {"and", "the", "for", "with", "from", "that", "this", "are", "was", "were", "you", "your", "into", "about", "am", "an", "is", "to", "of", "in", "on", "at", "by", "as", "be", "or", "it", "what", "how", "does", "did", "can", "could", "would", "should", "will", "do", "me", "my", "please", "tell", "show", "give", "find", "explain", "define", "who", "when", "where", "why", "which", "a", "i"}
    return {word for word in re.findall(r"[a-z0-9]+", str(text or "").lower()) if len(word) > 1 and word not in stopwords}


CONCEPT_GROUPS = [
    {"ai", "artificial intelligence"},
    {"llm", "large language model", "large language models"},
    {"ml", "machine learning"},
    {"dl", "deep learning"},
    {"nlp", "natural language processing"},
    {"cv", "computer vision"},
    {"ev", "electric vehicle", "electric vehicles"},
    {"climate change", "global warming"},
    {"gdp", "gross domestic product"},
    {"solar energy", "photovoltaic", "solar power"},
    {"quantum computing", "quantum computer"},
    {"cybersecurity", "computer security"},
]


def expand_concepts(query_terms):
    """Small, explicit alias map; this is query expansion, not neural embeddings."""
    expanded = set(query_terms)
    phrases = set()
    for group in CONCEPT_GROUPS:
        matched_phrase = False
        for phrase in group:
            phrase_terms = terms(phrase)
            if phrase_terms and phrase_terms <= query_terms:
                matched_phrase = True
        # Match an actual alias or phrase, not a shared generic word such as
        # "energy" in a query about renewable energy.
        if matched_phrase:
            for phrase in group:
                phrase_terms = terms(phrase)
                expanded.update(phrase_terms)
                if len(phrase_terms) > 1:
                    phrases.add(phrase)
    return expanded, phrases



def _vector_features(record):
    """Sparse, field-weighted term/bigram features; this is not a neural embedding."""
    fields = [(record.get("title") or "", 3.0),
              (record.get("summary") or "", 1.0),
              (" ".join(record.get("tags") or []), 0.6)]
    features = {}
    for value, weight in fields:
        words = [w for w in re.findall(r"[a-z0-9]+", str(value).lower()) if len(w) > 1]
        for word in words:
            key = "w:" + word
            features[key] = features.get(key, 0.0) + weight
        for left, right in zip(words, words[1:]):
            key = "b:" + left + "_" + right
            features[key] = features.get(key, 0.0) + weight * 0.7
    return features


def _cosine(left, right):
    if not left or not right:
        return 0.0
    dot = sum(value * right.get(key, 0.0) for key, value in left.items())
    a = math.sqrt(sum(value * value for value in left.values()))
    b = math.sqrt(sum(value * value for value in right.values()))
    return dot / (a * b) if a and b else 0.0


def select_diverse_records(ranked, limit=3):
    """Prefer relevant records that add information beyond already selected excerpts."""
    remaining = list(ranked)
    if not remaining or limit <= 0:
        return []
    scale = max(1.0, max(float(row.get("brain_score") or 0) for row in remaining))

    def signature(row):
        return terms(row.get("title", "")) | terms(str(row.get("summary", ""))[:400])

    def similarity(left, right):
        a, b = signature(left), signature(right)
        return len(a & b) / len(a | b) if a or b else 0.0

    selected = []
    while remaining and len(selected) < min(limit, 20):
        def value(row):
            redundancy = max((similarity(row, other) for other in selected), default=0.0)
            same_source = bool(row.get("source")) and any(
                row.get("source") == other.get("source") for other in selected
            )
            return float(row.get("brain_score") or 0) / scale - 0.30 * redundancy - 0.05 * same_source

        best = max(remaining, key=value)
        remaining.remove(best)
        if any((best.get("url") and best.get("url") == other.get("url")) or
               (best.get("id") and best.get("id") == other.get("id")) for other in selected):
            continue
        selected.append(best)
    return selected


def rank_records(query, records, feedback=None, limit=10):
    """Hybrid lexical/concept-alias IDF ranking with field weights, freshness and feedback."""
    wanted = terms(query)
    expanded, concept_phrases = expand_concepts(wanted)
    feedback = feedback or {}
    corpus = list(records)
    if not wanted or not corpus:
        return []
    tokenized = []
    vectorized = []
    document_frequency = {term: 0 for term in expanded}
    feature_df = {}
    for record in corpus:
        title_terms = terms(record.get("title") or "")
        summary_terms = terms(record.get("summary") or "")
        tag_terms = terms(" ".join(record.get("tags") or []))
        all_terms = title_terms | summary_terms | tag_terms
        for term in expanded:
            if term in all_terms:
                document_frequency[term] += 1
        tokenized.append((title_terms, summary_terms, tag_terms))
        vector = _vector_features(record)
        vectorized.append(vector)
        for feature in vector:
            feature_df[feature] = feature_df.get(feature, 0) + 1
    total_docs = len(corpus)
    idf = {term: math.log(1 + (total_docs - df + 0.5) / (df + 0.5)) for term, df in document_frequency.items()}
    query_vector = {"w:" + term: 1.0 for term in wanted}
    for term in expanded - wanted:
        query_vector["w:" + term] = 0.35
    for feature, value in list(query_vector.items()):
        df = feature_df.get(feature, 0)
        query_vector[feature] = value * math.log(1 + (total_docs + 1) / (df + 1))
    expanded_only = expanded - wanted
    now = datetime.now(timezone.utc)
    ranked = []
    for record, (title_terms, summary_terms, tag_terms), vector in zip(corpus, tokenized, vectorized):
        title_hits = expanded & title_terms
        summary_hits = expanded & summary_terms
        tag_hits = expanded & tag_terms
        matched = title_hits | summary_hits | tag_hits
        if not matched:
            continue
        direct_hits = wanted & matched
        expanded_hits = expanded_only & matched
        lexical = sum(idf[t] * (3.0 * (t in title_hits) + 1.0 * (t in summary_hits) + 0.35 * (t in tag_hits)) for t in direct_hits)
        lexical += 0.35 * sum(idf[t] * (3.0 * (t in title_hits) + 1.0 * (t in summary_hits) + 0.35 * (t in tag_hits)) for t in expanded_hits)
        lexical /= max(1.0, len(wanted) ** 0.5)
        quality = max(0, min(100, int(record.get("quality_score") or 0))) / 100
        freshness = 0.0
        stamp = record.get("published") or record.get("collected_at")
        try:
            parsed = datetime.fromisoformat(str(stamp).replace("Z", "+00:00"))
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=timezone.utc)
            age_days = max(0.0, (now - parsed.astimezone(timezone.utc)).total_seconds() / 86400)
            freshness = 1.0 / (1.0 + age_days / 30.0)
        except (TypeError, ValueError):
            pass
        vote = max(-2, min(2, int(feedback.get(str(record.get("id")), 0))))
        normalized_query = " ".join(re.findall(r"[a-z0-9]+", str(query).lower()))
        normalized_title = " ".join(re.findall(r"[a-z0-9]+", str(record.get("title") or "").lower()))
        phrase_bonus = 1.5 if normalized_query and normalized_query in normalized_title else 0.0
        document_vector = {}
        for feature, tf in vector.items():
            df = feature_df.get(feature, 0)
            document_vector[feature] = (1.0 + math.log(tf)) * math.log(1 + (total_docs + 1) / (df + 1))
        vector_cosine = _cosine(query_vector, document_vector)
        cosine_bonus = vector_cosine * 1.25
        score = lexical + cosine_bonus + quality * 0.5 + freshness * 0.25 + vote * 0.2 + phrase_bonus
        item = dict(record)
        item["brain_score"] = round(score, 6)
        item["vector_cosine"] = round(vector_cosine, 6)
        item["match_terms"] = sorted(matched)
        item["direct_match_terms"] = sorted(direct_hits)
        item["concept_match_terms"] = sorted(expanded_hits)
        item["relevance_breakdown"] = {"idf_weighted_lexical": round(lexical, 6), "tfidf_cosine": round(vector_cosine, 6), "cosine_bonus": round(cosine_bonus, 6), "direct_match_count": len(direct_hits), "concept_alias_match_count": len(expanded_hits), "title_matches": len(title_hits), "summary_matches": len(summary_hits), "tag_matches": len(tag_hits), "quality_bonus": round(quality * 0.5, 4), "freshness_bonus": round(freshness * 0.25, 4), "feedback_bonus": round(vote * 0.2, 4), "phrase_bonus": phrase_bonus}
        ranked.append(item)
    ranked.sort(key=lambda item: (item["brain_score"], item.get("quality_score") or 0), reverse=True)
    return ranked[:max(1, min(int(limit), 20))]


def attach_shared_brain(app, namespace):
    @app.get("/api/brain")
    def shared_brain_status():
        records = namespace["records"]
        count = len(records)
        if namespace["turso_configured"]():
            conn = None
            try:
                conn = namespace["turso_connect"]()
                count = conn.execute("SELECT COUNT(*) FROM records").fetchone()[0]
            finally:
                if conn is not None:
                    conn.close()
        values = list(records.values())
        ready = sum(1 for item in values if len(str(item.get("summary") or "")) >= 120 and int(item.get("quality_score") or 0) >= 70)
        return {"brain_version": "2.1", "scope": "shared", "records": count,
                "indexed_in_memory": len(values), "training_candidates_loaded": ready,
                "retrieval": "hybrid lexical+concept-alias+TF-IDF-cosine+freshness", "model_training": "not_started",
                "fine_tuning": "disabled_until_explicit_approval", "external_ai_calls": 0}

    @app.get("/api/brain/search")
    def shared_brain_search(q: str = Query(..., min_length=2), limit: int = Query(10, ge=1, le=20)):
        items = list(namespace["records"].values())
        if namespace["turso_configured"]():
            matched = namespace["search_database"](sorted(expand_concepts(terms(q))[0]), limit=500)
            if matched is not None:
                items = matched
        results = rank_records(q, items, limit=limit)
        return {"query": q, "scope": "shared", "brain_version": "2.1",
                "results": results, "count": len(results)}


def attach_personal_brain(app, namespace):
    legacy_search = namespace["search_user"]

    def brain_search_user(uid, query, limit=8):
        query_terms = sorted(expand_concepts(terms(query))[0])
        if not query_terms:
            return []
        clauses = []
        params = [uid]
        for term in query_terms:
            clauses.append("(lower(title) LIKE ? OR lower(COALESCE(summary,'')) LIKE ? OR lower(COALESCE(tags_json,'')) LIKE ?)")
            params.extend(["%" + term + "%"] * 3)
        params.append(min(max(int(limit) * 5, 20), 100))
        conn = namespace["db"]()
        try:
            rows = conn.execute("SELECT id,title,summary,url,source,category,published,collected_at,quality_score FROM datara_personal_records WHERE user_id=? AND (" + " OR ".join(clauses) + ") ORDER BY collected_at DESC LIMIT ?", params).fetchall()
            keys = ["id","title","summary","url","source","category","published","collected_at","quality_score"]
            candidates = [dict(zip(keys, row)) for row in rows]
            feedback_rows = conn.execute("SELECT record_id, SUM(rating) FROM datara_personal_feedback WHERE user_id=? GROUP BY record_id", [uid]).fetchall()
            feedback = {row[0]: row[1] for row in feedback_rows}
        finally:
            conn.close()
        return rank_records(query, candidates, feedback=feedback, limit=limit)

    # Existing /search and MCP tools now benefit from Brain 2.0 ranking.
    namespace["search_user"] = brain_search_user

    @app.get("/api/personal/brain")
    def personal_brain_status(authorization: str = Header(default="")):
        uid = namespace["user_from_header"](authorization)
        conn = namespace["db"]()
        try:
            total = conn.execute("SELECT COUNT(*) FROM datara_personal_records WHERE user_id=?", [uid]).fetchone()[0]
            ready = conn.execute("""SELECT COUNT(*) FROM datara_personal_records
                WHERE user_id=? AND length(COALESCE(summary,''))>=120 AND COALESCE(quality_score,0)>=70""", [uid]).fetchone()[0]
            feedback = conn.execute("SELECT COUNT(*) FROM datara_personal_feedback WHERE user_id=?", [uid]).fetchone()[0]
            sources = conn.execute("SELECT COUNT(DISTINCT source) FROM datara_personal_records WHERE user_id=?", [uid]).fetchone()[0]
            return {"brain_version": "2.0", "scope": "personal", "records": total,
                    "sources_with_data": sources, "training_candidates": ready,
                    "feedback_events": feedback, "retrieval": "quality+relevance+freshness+personal-feedback",
                    "model_training": "not_started", "fine_tuning": "disabled_until_explicit_approval",
                    "external_ai_calls": 0}
        finally:
            conn.close()

    @app.get("/api/personal/brain/search")
    def personal_brain_search(q: str = Query(..., min_length=2), limit: int = Query(10, ge=1, le=20),
                              authorization: str = Header(default="")):
        uid = namespace["user_from_header"](authorization)
        conn = namespace["db"]()
        try:
            rows = conn.execute("""SELECT id,title,summary,url,source,category,published,collected_at,quality_score,tags_json
                FROM datara_personal_records WHERE user_id=? ORDER BY collected_at DESC LIMIT 500""", [uid]).fetchall()
            feedback_rows = conn.execute("""SELECT record_id, SUM(rating) FROM datara_personal_feedback
                WHERE user_id=? GROUP BY record_id""", [uid]).fetchall()
            feedback = {row[0]: row[1] for row in feedback_rows}
            items = []
            for row in rows:
                items.append({"id":row[0],"title":row[1],"summary":row[2],"url":row[3],"source":row[4],
                              "category":row[5],"published":row[6],"collected_at":row[7],
                              "quality_score":row[8],"tags":__import__("json").loads(row[9] or "[]")})
            results = rank_records(q, items, feedback=feedback, limit=limit)
            return {"query":q,"scope":"personal","brain_version":"2.0","results":results,"count":len(results)}
        finally:
            conn.close()

    @app.post("/api/personal/brain/feedback")
    def personal_brain_feedback(payload: dict, authorization: str = Header(default="")):
        uid = namespace["user_from_header"](authorization)
        record_id = str(payload.get("record_id") or "").strip()
        try:
            rating = int(payload.get("rating"))
        except (TypeError, ValueError):
            raise HTTPException(422, "rating must be -1 or 1")
        if not record_id or len(record_id) > 128 or rating not in (-1, 1):
            raise HTTPException(422, "Provide a record_id and rating of -1 or 1")
        conn = namespace["db"]()
        try:
            exists = conn.execute("SELECT 1 FROM datara_personal_records WHERE user_id=? AND id=?",
                                  [uid, record_id]).fetchone()
            if not exists:
                raise HTTPException(404, "Record not found in this personal knowledge base")
            conn.execute("""INSERT INTO datara_personal_feedback(user_id,record_id,rating,updated_at)
                VALUES(?,?,?,?) ON CONFLICT(user_id,record_id) DO UPDATE SET
                rating=excluded.rating,updated_at=excluded.updated_at""",
                [uid, record_id, rating, namespace["now"]()])
            conn.commit()
            return {"saved": True, "scope": "personal", "record_id": record_id,
                    "rating": rating, "message": "Feedback will influence future personal search ranking."}
        finally:
            conn.close()
