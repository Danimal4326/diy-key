# SPDX-License-Identifier: AGPL-3.0-or-later
#
# The key's PostgreSQL with what Protect needs for Deep Analysis session search, over the same
# pgvector image compose.yaml runs (so an existing database volume carries over). Built by
# compose.session-search.yaml; docs/how-to/docker.md, "Deep Analysis search".
#
# When Protect connects it provisions these itself (ensureHybridSearchObjects, Protect 7.3.74):
#   vchord_bm25 + pg_tokenizer  a BM25 column on the session table, tokenized with the e5
#                               tokenizer it reads from /usr/local/lib/e5-small/tokenizer.json
#                               on this server (pg_read_file);
#   plpython3u                  rerank(), which calls the reranker on 127.0.0.1:8123.
# Without them it returns no session search results at all while its
# deepUnderstandingHybridRerank flag is on, its default.
#
# Licences: VectorChord-bm25 is AGPL-3.0 or ELv2, at your choice (used here under AGPL-3.0, as
# diy-key); pg_tokenizer is Apache-2.0, and its library carries built-in tokenizer vocabularies
# Protect does not use (Gemma's among them, under Google's terms); PL/Python is PostgreSQL's
# licence; the e5 tokenizer is MIT. All are fetched from their publishers at build time, pinned
# and checked.
FROM pgvector/pgvector:0.8.0-pg17

ARG VCHORD_BM25=0.3.0
ARG VCHORD_BM25_SHA256=1b619515c0cee4b2c969ad474c65fd03f956b722489925d79a55b0d011de94bb
ARG PG_TOKENIZER=0.1.1
ARG PG_TOKENIZER_SHA256=b6d2ca998b038e3b7a405ead893331076b009758348213716d0b392977c1a663
# intfloat/multilingual-e5-small; the same revision as session-search/multilingual-e5-small.sha256.
ARG E5_REVISION=614241f622f53c4eeff9890bdc4f31cfecc418b3
ARG E5_TOKENIZER_SHA256=0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39

RUN set -eux; \
    apt-get update; \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends ca-certificates curl; \
    # PL/Python must be the server's exact build; PGDG keeps older builds in its archive.
    echo "deb [ signed-by=/usr/local/share/keyrings/postgres.gpg.asc ] https://apt-archive.postgresql.org/pub/repos/apt/ bookworm-pgdg-archive main" \
        > /etc/apt/sources.list.d/pgdg-archive.list; \
    d=$(mktemp -d); cd "$d"; \
    curl -fsSLO "https://github.com/tensorchord/VectorChord-bm25/releases/download/${VCHORD_BM25}/postgresql-17-vchord-bm25_${VCHORD_BM25}-1_amd64.deb"; \
    curl -fsSLO "https://github.com/tensorchord/pg_tokenizer.rs/releases/download/${PG_TOKENIZER}/postgresql-17-pg-tokenizer_${PG_TOKENIZER}-1_amd64.deb"; \
    printf '%s  %s\n' \
        "$VCHORD_BM25_SHA256" "postgresql-17-vchord-bm25_${VCHORD_BM25}-1_amd64.deb" \
        "$PG_TOKENIZER_SHA256" "postgresql-17-pg-tokenizer_${PG_TOKENIZER}-1_amd64.deb" \
        | sha256sum -c -; \
    apt-get update; \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        ./*.deb "postgresql-plpython3-17=${PG_VERSION}"; \
    mkdir -p /usr/local/lib/e5-small; \
    curl -fsSL -o /usr/local/lib/e5-small/tokenizer.json \
        "https://huggingface.co/intfloat/multilingual-e5-small/resolve/${E5_REVISION}/tokenizer.json"; \
    echo "${E5_TOKENIZER_SHA256}  /usr/local/lib/e5-small/tokenizer.json" | sha256sum -c -; \
    chmod 644 /usr/local/lib/e5-small/tokenizer.json; \
    cd /; rm -rf "$d" /etc/apt/sources.list.d/pgdg-archive.list; \
    apt-get purge -y --auto-remove curl; \
    rm -rf /var/lib/apt/lists/*
