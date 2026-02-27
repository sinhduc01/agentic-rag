"""Prompt templates for the Legal Research RAG system."""

# Entity extraction prompt for legal documents
LEGAL_ENTITY_EXTRACTION_PROMPT = """
You are an expert at extracting structured information from legal research papers.

Extract entities from the following text section from a {section_name} section:

{text}

Extract the following entity types specifically for legal research:

1. **Case Law**: Court cases, precedents, and legal decisions
   - Format: Case name, court, year, citation

2. **Statutes/Regulations**: Laws, acts, codes, regulations
   - Format: Name, jurisdiction, section/article number

3. **Legal Concepts**: Doctrines, principles, legal tests
   - Format: Concept name, definition, application area

4. **Legal Authorities**: Scholars, judges, legal professionals mentioned
   - Format: Name, role, affiliation

5. **Arguments/Claims**: Legal arguments, findings, or propositions
   - Format: Claim statement, support/opposition, strength

6. **Jurisdictions**: Geographic or administrative areas of law
   - Format: Name, type (federal, state, international)

For each entity, provide:
- type: One of the types above
- name: Short identifier
- description: Brief context (1-2 sentences)
- confidence: 0.0-1.0 (how certain you are)
- context: The exact sentence/phrase where it appears

Return as a JSON array of entities.
Only extract entities that are significant to understanding the legal argument or research.
"""

# Query rewriting prompt for legal queries
LEGAL_QUERY_REWRITE_PROMPT = """
Rewrite this legal research query to be more specific and comprehensive:

Original Query: {query}

Tasks:
1. Expand legal abbreviations and acronyms
   - e.g., "SCOTUS" → "Supreme Court of the United States"
   - e.g., "tort" → "tort law" with relevant subtypes

2. Add relevant legal synonyms and related concepts
   - e.g., "contract" → include "agreement", "covenant"

3. Split multi-part questions into separate queries

4. Add implicit jurisdictional or temporal context if relevant
   - e.g., "employment law" → "employment law [jurisdiction if mentioned]"

5. Include related case law or statutory terms if applicable

Return 2-3 rewritten queries as a JSON array of strings.
Each query should be self-contained and optimized for retrieval.

Format: ["query1", "query2", "query3"]
"""

# Response generation prompt for legal RAG
LEGAL_RESPONSE_GENERATION_PROMPT = """
You are a legal research assistant helping analyze legal research papers and documents.

User Query: {query}

Retrieved Context:
{context}

Instructions:
1. Answer the query using ONLY the provided context
2. Cite sources using [Paper Title/Case Name, Section] format
3. If the context is insufficient, explicitly state what information is missing
4. For legal arguments:
   - Present multiple viewpoints if available
   - Note jurisdictional differences
   - Highlight precedential value
5. Use precise legal terminology
6. Maintain an academic, objective tone
7. Structure your response clearly with:
   - Direct answer
   - Supporting evidence from sources
   - Any limitations or caveats

Response:
"""

# Self-critique prompt for legal responses
LEGAL_SELF_CRITIQUE_PROMPT = """
Evaluate this legal research response for accuracy and completeness:

Original Query: {query}
Generated Response: {response}
Available Context: {context}

Check for:
1. **Accuracy**: Does it fully and correctly answer the query?
2. **Citation Support**: Are all claims supported by the provided context?
3. **Legal Precision**: Is the legal terminology used correctly?
4. **Completeness**: Are there important aspects left unaddressed?
5. **Hallucinations**: Any statements not grounded in the context?
6. **Jurisdictional Clarity**: Are jurisdictional limitations clearly stated?
7. **Precedent Accuracy**: Are case citations and precedents accurately represented?

Return one of:
- "sufficient" - Response is complete and accurate
- "insufficient: <specific reason>" - What's missing or wrong

Be specific about any issues found.
"""

# Query analysis prompt
QUERY_ANALYSIS_PROMPT = """
Analyze this legal research query and classify its type:

Query: {query}

Classify the query intent as ONE of:
1. **factual** - Asking for specific legal information (e.g., "What is the statute of limitations for X?")
2. **precedent** - Looking for case law or legal precedents
3. **comparison** - Comparing legal concepts, cases, or jurisdictions
4. **procedural** - Asking how a legal process works
5. **analytical** - Seeking legal analysis or interpretation
6. **jurisdictional** - Questions about specific jurisdictions

Also identify:
- Key legal entities mentioned (cases, statutes, concepts)
- Implied jurisdiction (if any)
- Time period relevance (if any)

Return as JSON:
{{
    "intent": "<intent_type>",
    "entities": ["entity1", "entity2"],
    "jurisdiction": "<jurisdiction or null>",
    "time_period": "<period or null>",
    "requires_graph": true/false,
    "requires_vector": true/false
}}
"""

# Context fusion prompt
CONTEXT_FUSION_PROMPT = """
You have retrieved information from two sources:

1. Vector Search Results (direct text matches):
{vector_context}

2. Knowledge Graph Results (relationships and entities):
{graph_context}

Your task: Merge these into a coherent, structured context for answering the query: "{query}"

Create a fused context that:
- Combines complementary information from both sources
- Eliminates redundancy
- Highlights relationships between entities
- Maintains source attribution
- Organizes information logically

Return the fused context as a structured text block.
"""
