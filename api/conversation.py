"""Short conversational turns that do not require a knowledge lookup."""
import re
from datetime import datetime, timezone


def conversational_answer(message, history):
    text = re.sub(r"[.!?,]+$", "", message.strip().casefold()).strip()
    text = re.sub(r"^(hi|hello|hey)[,!. ]+how are you", "how are you", text)
    if re.fullmatch(r"(hi|hello|hey|hiya|howdy)( there| datara)?", text):
        return "Hi! I'm DATARA. What would you like to know?"
    if re.fullmatch(r"good (morning|afternoon|evening)", text):
        return f"Good {text.split()[-1]}! How can I help?"
    if re.fullmatch(r"(how are you( doing| today)?|how's it going|how do you do|what's up|whats up)", text):
        return "I'm ready to help. What would you like to talk about?"
    if re.fullmatch(r"(thanks|thank you|thanks a lot|thank you very much|thx)", text):
        return "You're welcome!"
    if re.fullmatch(r"(bye|goodbye|see you|see you later|good night)", text):
        return "See you later!"
    if re.fullmatch(r"(who are you|what are you|what is datara|what's datara)", text):
        return "I'm DATARA, a chat interface that answers using its indexed knowledge and source records."
    if re.fullmatch(r"(help|what can you do|how can you help( me)?|can you help( me)?)", text):
        return "I can answer questions using DATARA's indexed sources, calculate basic arithmetic, and help with simple conversation. Ask me a question."
    if re.fullmatch(r"(ok|okay|sure|got it|alright|yes|no)", text):
        return "What would you like to do next?"
    if re.fullmatch(r"(what('s| is) (the )?(time|date)( now| today)?|what day is it( today)?)", text):
        now = datetime.now(timezone.utc)
        return f"Current UTC date and time: {now:%A, %B %d, %Y at %H:%M}."
    name = re.fullmatch(r"my name is ([\w][\w '\-]{0,48})", text)
    if name:
        original = re.sub(r"[.!?,]+$", "", message.strip()).split(None, 3)[-1]
        return f"Nice to meet you, {original}!"
    if re.fullmatch(r"(what is my name|what's my name|do you know my name)", text):
        for item in reversed(history):
            if item.role == "user":
                match = re.fullmatch(r"my name is ([\w][\w '\-]{0,48})[.!?,]*", item.content.strip(), re.I)
                if match:
                    return f"You told me your name is {match.group(1).rstrip(' .!?,')}."
        return "You haven't told me your name in this conversation."
    return None
