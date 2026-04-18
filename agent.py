from dotenv import load_dotenv

from livekit import agents
from livekit.agents import AgentServer, AgentSession, Agent

from livekit.plugins import silero
from livekit.plugins.turn_detector.multilingual import MultilingualModel
from livekit.plugins.openai import LLM  # ← changed from OpenAI to LLM

load_dotenv(".env")


class Assistant(Agent):
    def __init__(self) -> None:
        super().__init__(
            instructions="""
You are a helpful voice AI assistant.
You answer user questions clearly and concisely.
Your tone is friendly and natural.
"""
        )


server = AgentServer()


@server.rtc_session(agent_name="my-agent")
async def my_agent(ctx: agents.JobContext):

    print("Agent session started")

    session = AgentSession(
        stt="deepgram/nova-3:multi",
        llm=LLM(model="gpt-4.1-mini"),  # ← changed from OpenAI(...) to LLM(...)
        tts="cartesia/sonic-3",
        vad=silero.VAD.load(),
        turn_detection=MultilingualModel(),
    )

    await session.start(
        room=ctx.room,
        agent=Assistant(),
    )

    await session.generate_reply(
        instructions="Greet the user and ask how you can help."
    )


if __name__ == "__main__":
    agents.cli.run_app(server)
