"""DATARA Brain 2.0: deterministic, zero-cost knowledge ranking and readiness metrics.

This module does not train or call a foundation model. It improves retrieval using
record quality, lexical relevance, freshness, and explicitly submitted feedback.
"""
import re
from datetime import datetime, timezone
from fastapi import Header, HTTPException, Query


def terms(text):
    stopwords = {"and", "the", "for", "with", "from", "that", "this", "are", "was", "were", "you", "your", "into", "about", "am", "an", "is", "to", "of", "in", "on", "at", "by", "as", "be", "or", "it", "what", "how", "does", "did", "can", "could", "would", "should", "will", "do", "me", "my", "please", "tell", "show", "give", "find", "explain", "define", "who", "when", "where", "why", "which", "a", "i"}
    return {word for word in re.findall(r"[a-z0-9]+", str(text or "").lower()) if len(word) > 1 and word not in stopwords}


def rank_records(query, records, feedback=None, limit=10):
    """Rank records without external services; return copies with explainable scores."""
    wanted = terms(query)
    feedback = feedback or {}
    ranked = []
    now = datetime.now(timezone.utc)
    for record in records:
        title = str(record.get("title") or "")
        summary = str(record.get("summary") or "")
        title_terms = terms(title)
        summary_terms = terms(summary)
        tag_terms = terms(" ".join(record.get("tags") or []))
        overlap_title = len(wanted & title_terms)
        overlap_summary = len(wanted & summary_terms)
        overlap_tags = len(wanted & tag_terms)
        overlap = overlap_title + overlap_summary + overlap_tags
        if not overlap:
            continue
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
        title_phrase = " ".join(sorted(wanted))
        normalized_title = " ".join(re.findall(r"[a-z0-9]+", title.lower()))
        phrase_bonus = 12 if title_phrase and title_phrase in normalized_title else 0
        score = overlap_title * 14 + overlap_summary * 5 + overlap_tags * 2 + phrase_bonus + quality * 2 + freshness + vote * 1.5
        item = dict(record)
        item["brain_score"] = round(score, 3)
        item["match_terms"] = sorted((wanted & title_terms) | (wanted & summary_terms) | (wanted & tag_terms))
        item["relevance_breakdown"] = {"title_matches":overlap_title,"summary_matches":overlap_summary,"tag_matches":overlap_tags,"phrase_bonus":phrase_bonus}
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
        return {"brain_version": "2.0", "scope": "shared", "records": count,
                "indexed_in_memory": len(values), "training_candidates_loaded": ready,
                "retrieval": "quality+relevance+freshness", "model_training": "not_started",
                "fine_tuning": "disabled_until_explicit_approval", "external_ai_calls": 0}

    @app.get("/api/brain/search")
    def shared_brain_search(q: str = Query(..., min_length=2), limit: int = Query(10, ge=1, le=20)):
        items = list(namespace["records"].values())
        if namespace["turso_configured"]():
            matched = namespace["search_database"](list(terms(q)), limit=500)
            if matched is not None:
                items = matched
        results = rank_records(q, items, limit=limit)
        return {"query": q, "scope": "shared", "brain_version": "2.0",
                "results": results, "count": len(results)}


def attach_personal_brain(app, namespace):
    legacy_search = namespace["search_user"]

    def brain_search_user(uid, query, limit=8):
        query_terms = sorted(terms(query))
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
