PAII Systems
=================

# PAII Systems

PAII is a local-first document search system for building private, searchable knowledge bases from text and PDF files.

It extracts and chunks documents, generates embeddings, stores them in FAISS, and returns relevant passages with source metadata. PAII can run with local models for privacy or use remote providers when additional capability is needed.

## Why I built it

Important context is often scattered across documents, project folders, and AI conversations. PAII creates a searchable layer over that information so users can retrieve relevant material without manually reviewing every file.

Potential uses include:

- Internal company knowledge bases
- Project and client documentation
- Research archives
- Personal AI memory systems
- Document-grounded AI assistants

## Features

- Text and PDF ingestion
- Configurable chunking with source metadata
- Local Sentence Transformer embeddings
- Optional OpenAI embeddings
- Persistent FAISS vector index
- Command-line and Python interfaces
- Search results with source provenance
- Modular support for OpenAI, DeepSeek, and local language models

## How it works

```text
Documents
   ↓
Extract and clean text
   ↓
Split into overlapping chunks
   ↓
Generate embeddings
   ↓
Store vectors in FAISS
   ↓
Search and return relevant source passages
