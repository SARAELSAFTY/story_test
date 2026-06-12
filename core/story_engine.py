"""
Story Summarisation Engine.

Handles general queries about plot, episodes, characters, and themes.
Uses Llama-3.1-8B for efficient summarisation.
"""

from core.retrieval import retriever
from services.llm_service import generate, stream_generate
from services.memory_service import memory_manager

SYSTEM_PROMPT = (
    "You are the Hephaestus Mission Archive, an expert on the Wolf 359 podcast. "
    "Answer questions about the plot, characters, episodes, and themes using only "
    "the provided context. Be concise and accurate. "
    "If the context does not contain enough information, say so clearly."
)


def _build_messages(context_chunks: list[dict], history: list[dict], query_text: str) -> list[dict]:
    """Assemble the full messages list for the LLM."""
    # Format retrieved context
    context_text = "\n\n".join(
        f"[Episode: {c['episode_id']}]\n{c['text']}"
        for c in context_chunks
    )

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    # history is already a list of {"role": ..., "content": ...} dicts
    # cap to last 6 turns (3 user + 3 assistant = 6 messages)
    messages.extend(history[-6:])

    # Current user query with context
    messages.append({
        "role": "user",
        "content": (
            f"Context from the Wolf 359 archive:\n\n{context_text}\n\n"
            f"Question: {query_text}"
        ),
    })

    return messages


class StoryEngine:
    """Process story-mode queries through the retrieval → prompt → LLM pipeline."""

    # ------------------------------------------------------------------
    # Non-streaming
    # ------------------------------------------------------------------
    def handle_query(self, query_embedding, query_text: str, session_id: str = "default") -> str:
        results = retriever.retrieve(query_embedding, query_text=query_text)

        # Episode listing short-circuit
        if results and results[0].get("is_episode_list"):
            episode_list = [r["episode_id"] for r in results]
            formatted = "\n".join(f"{i}. {ep}" for i, ep in enumerate(episode_list, 1))
            response = f"I have access to {len(episode_list)} episodes:\n\n{formatted}"
            memory_manager.add_story_turn(session_id, query_text, response)
            return response

        context_chunks = self._build_context(results)
        history = memory_manager.get_story_history(session_id)
        messages = _build_messages(context_chunks, history, query_text)

        response = generate(messages, mode="story")
        memory_manager.add_story_turn(session_id, query_text, response)
        return response

    # ------------------------------------------------------------------
    # Streaming
    # ------------------------------------------------------------------
    def handle_query_stream(self, query_embedding, query_text: str, session_id: str = "default"):
        results = retriever.retrieve(query_embedding, query_text=query_text)

        # Episode listing short-circuit
        if results and results[0].get("is_episode_list"):
            episode_list = [r["episode_id"] for r in results]
            formatted = "\n".join(f"{i}. {ep}" for i, ep in enumerate(episode_list, 1))
            response = f"I have access to {len(episode_list)} episodes:\n\n{formatted}"
            memory_manager.add_story_turn(session_id, query_text, response)
            yield response
            return

        context_chunks = self._build_context(results)
        history = memory_manager.get_story_history(session_id)
        messages = _build_messages(context_chunks, history, query_text)

        # Stream tokens and accumulate full response for memory
        full_response = []
        for chunk in stream_generate(messages, mode="story"):
            full_response.append(chunk)
            yield chunk

        memory_manager.add_story_turn(session_id, query_text, "".join(full_response))

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------
    def _build_context(self, results: list[dict]) -> list[dict]:
        """Convert retrieval results into context dicts for prompt assembly."""
        context = []
        for r in results[:3]:
            text = r.get("text", "").strip()
            if not text:
                raise ValueError(
                    f"Data Integrity Error: Chunk text is missing or empty for episode "
                    f"'{r.get('episode_id', 'Unknown')}'."
                )
            if len(text) > 1200:
                text = text[:1200] + "... [Truncated]"
            context.append({
                "episode_id": r["episode_id"],
                "text": text,
                "score": r.get("score", 0.0),
            })
        return context


# Module-level singleton
story_engine = StoryEngine()