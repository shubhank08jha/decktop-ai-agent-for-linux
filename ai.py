#!/usr/bin/env python3
"""
Advanced AI Assistant with Google Gemini API
- Ask any question and get AI answers
- Voice commands (speech-to-text)
- Text-to-speech responses
- Open URLs and apps
- Set alarms
- Wikipedia lookups
- Tell the time
"""

import google.generativeai as genai
import wikipedia
import argparse
import subprocess
import webbrowser
import re
import sys
import time
import datetime
import threading
from typing import Optional
import json
from pathlib import Path
import os

# Try to import voice/speech libraries
try:
    import speech_recognition as sr
    SPEECH_RECOGNITION_AVAILABLE = True
except ImportError:
    SPEECH_RECOGNITION_AVAILABLE = False

try:
    import pyttsx3
    TTS_AVAILABLE = True
except ImportError:
    TTS_AVAILABLE = False

# Google API Configuration
GOOGLE_API_KEY = "AIzaSyBWPX2M_aKhOTUjApNwybl8O5TAqN57xRs"
MODEL_NAME = "gemini-2.5-flash"

# Memory storage (file next to this script)
MEMORY_FILE = Path(__file__).parent.joinpath(".ai_memory.json")

# Session/Temporary memory (cleared when assistant closes)
SESSION_MEMORY = []
# When True, short factual questions will be routed to Wikipedia automatically
AUTO_WIKIPEDIA_MODE = True


def load_memory():
    try:
        if MEMORY_FILE.exists():
            with open(MEMORY_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        return []
    except Exception as e:
        print(f"⚠️ Failed to load memory: {e}")
        return []


def save_memory(mem):
    try:
        # Use atomic write to prevent corruption
        temp_file = Path(MEMORY_FILE).with_suffix(".tmp")
        with open(temp_file, "w", encoding="utf-8") as f:
            json.dump(mem, f, ensure_ascii=False, indent=2)
        # Atomic rename (overwrites original)
        temp_file.replace(MEMORY_FILE)
        return True
    except Exception as e:
        print(f"⚠️ Failed to save memory: {e}")
        return False


def add_memory(text: str) -> dict:
    mem = load_memory()
    entry = {
        "id": int(time.time()),
        "timestamp": datetime.datetime.now().isoformat(),
    }

    # Support structured key:value memory (e.g. "name: Shubhank")
    if ":" in text:
        parts = text.split(":", 1)
        key = parts[0].strip()
        value = parts[1].strip()
        entry["key"] = key
        entry["value"] = value
        entry["text"] = f"{key}: {value}"
    else:
        entry["text"] = text

    mem.append(entry)
    save_memory(mem)
    return entry


def is_wiki_query(s: str) -> Optional[str]:
    """Return a topic string if the input looks like a Wikipedia query, otherwise None.

    Detects patterns like:
      - who is X
      - what is X
      - tell me about X
      - define X
      - search for X / look up X
    
    Excludes greetings and conversational inputs.
    Excludes personal/memory questions (what is my X, who is my X, etc.)
    """
    s = s.strip()
    lowered = s.lower()

    # Ignore obvious memory commands or conversational phrases
    if lowered.startswith(("remember", "i like", "i love", "my name is", "i am")):
        return None

    # Ignore personal/memory questions (what is MY name, who is MY friend, etc.)
    if re.search(r"\b(my|i|you|your|our)\b", lowered):
        # These are conversational, not wiki lookups
        return None

    # Ignore greetings and conversational starters
    greetings = [
        "hi", "hello", "hey", "good morning", "good afternoon", "good evening",
        "good night", "howdy", "greetings", "yo", "what's up", "how are you",
        "how do you do", "how's it going", "how's everything", "what's new",
        "what have you been up to", "nice to meet you", "pleasure to meet you",
        "thanks", "thank you", "cheers", "see you", "bye", "goodbye", "farewell",
        "take care", "talk soon", "catch you later", "how have you been",
        "what's happening"
    ]
    
    if lowered in greetings or lowered.startswith(tuple(greetings)):
        return None

    # Common wiki-like triggers
    patterns = [
        r"^who\s+(?:is|was)\s+(.+)$",
        r"^what\s+(?:is|'s|are)\s+(.+)$",
        r"^when\s+was\s+(.+)$",
        r"^where\s+is\s+(.+)$",
        r"^why\s+is\s+(.+)$",
        r"^why\s+did\s+(.+)$",
        r"^who\s+discovered\s+(.+)$",
        r"^biography\s+of\s+(.+)$",
        r"^history\s+of\s+(.+)$",
        r"^what\s+is\s+the\s+capital\s+of\s+(.+)$",
        r"^tell me about\s+(.+)$",
        r"^define\s+(.+)$",
        r"^search for\s+(.+)$",
        r"^look up\s+(.+)$",
        r"^explain\s+(.+)$",
        r"^give me (?:info|information) on\s+(.+)$",
        r"^how\s+does\s+(.+)\s+work\b",
    ]

    for pat in patterns:
        m = re.match(pat, s, flags=re.I)
        if m:
            topic = m.group(1).strip(" ?.!\n\r")
            # Avoid very short or very long grabs
            if 1 < len(topic.split()) <= 12:
                return topic
            else:
                return topic

    # Also treat short queries (1-5 words) as potential wiki lookups, unless they look like commands or conversational
    words = s.split()
    if 1 <= len(words) <= 5 and not re.search(r"\b(open|remember|find|forget|set|speak|voice|wikipedia|wiki|remember|my|i|you|me|how|what's|what is)\b", lowered):
        # avoid sentences that are obviously conversational
        if not re.search(r"\b(like|love|hate|prefer|think|want|need|are|can|could|would|should|will|do|does|did|have|has|had)\b", lowered):
            return s.strip(" ?.!\n\r")

    return None


def list_memories() -> list:
    return load_memory()


def find_memories(query: str) -> list:
    allm = load_memory()
    q = query.lower()
    return [m for m in allm if q in m.get("text", "").lower()]


def forget_memory(key: str):
    mem = load_memory()
    # try numeric index
    try:
        idx = int(key)
        if 0 <= idx < len(mem):
            removed = mem.pop(idx)
            save_memory(mem)
            return removed
        return None
    except Exception:
        # treat as keyword: remove all matching entries
        new = [m for m in mem if key.lower() not in m.get("text", "").lower()]
        if len(new) != len(mem):
            save_memory(new)
            return True
        return None


def add_session_memory(text: str) -> dict:
    """Add to temporary session memory (cleared when assistant closes)."""
    global SESSION_MEMORY
    entry = {
        "id": int(time.time()),
        "timestamp": datetime.datetime.now().isoformat(),
        "text": text,
    }
    SESSION_MEMORY.append(entry)
    return entry


def classify_memory_type(text: str) -> str:
    """Classify if memory should be PERMANENT or TEMPORARY.
    
    PERMANENT: Personal facts (name, family, preferences, phone, address, etc.)
    TEMPORARY: Current context, questions, transient info, time-bound items
    
    Returns: "permanent" or "temporary"
    """
    s = text.lower()
    
    # PERMANENT keywords: personal identity, relationships, preferences
    permanent_keywords = [
        "name:", "friend:", "family:", "brother", "sister", "cousin", "dad", "mom",
        "favorite", "like", "love", "hate", "prefer", "allergic", "birthday",
        "phone", "email", "address", "work", "job", "school", "company",
        "age:", "hobby", "pet", "car", "house"
    ]
    
    # TEMPORARY keywords: current state, temporary context, time-bound
    temporary_keywords = [
        "user asked:", "ai responded", "thinking", "conversation", "currently",
        "today", "tomorrow", "next week", "this week", "now", "right now",
        "just told", "mentioned", "said", "talking about"
    ]
    
    # Check for permanent keywords
    if any(kw in s for kw in permanent_keywords):
        return "permanent"
    
    # Check for temporary keywords
    if any(kw in s for kw in temporary_keywords):
        return "temporary"
    
    # Default: if it's a fact/statement without time context, treat as permanent
    # if it contains personal pronouns or descriptive info
    if any(pronoun in s for pronoun in ["my", "i ", "prefer", "like"]):
        return "permanent"
    
    # Otherwise temporary (context, questions, etc)
    return "temporary"


def get_session_context() -> str:
    """Return session memory as a formatted string for AI context."""
    global SESSION_MEMORY
    if not SESSION_MEMORY:
        return ""
    
    lines = ["Recent conversation context:"]
    for m in SESSION_MEMORY[-10:]:  # Last 10 session items
        lines.append(f"  - {m.get('text', '')}")
    return "\n".join(lines)


def auto_memorize_if_needed(user_text: str) -> bool:
    """Detects phrases that should be memorized automatically.

    Returns True if something was memorized.
    Also stores in session memory for immediate context.
    Intelligently classifies as PERMANENT or TEMPORARY.
    """
    if not user_text:
        return False

    s = user_text.strip()
    lowered = s.lower()

    # Patterns: "remember that X", "note that X"
    # Case-preserving regex on original string
    m = re.match(r"^(?:remember that|remember|note that)\s+(.+)$", s, flags=re.I)
    if m:
        text = m.group(1).strip() if m.group(1) else s
        # Personal facts go to permanent; explicit "remember" is treated as permanent
        add_memory(text)
        add_session_memory(f"User stated: {text}")
        print(f"\n✅ Saved!")
        speak("Okay — I've saved that to memory.")
        return True

    # Short personal facts: "my name is X" or "i am X"
    m2 = re.match(r"^(?:my name is|i am)\s+(.+)$", s, flags=re.I)
    if m2:
        value = m2.group(1).strip()
        # store as key:name (PERMANENT - identity)
        add_memory(f"name: {value}")
        add_session_memory(f"User's name is {value}")
        print(f"\n👋 Nice to meet you, {value}!")
        speak("Nice to meet you — I'll remember your name.")
        return True

    # Conversational preferences: "I like X", "I love X", "I hate X", "I prefer X"
    m3 = re.match(r"^(?:i|he|she|they)\s+(?:like|love|hate|prefer|enjoy)\s+(.+)$", s, flags=re.I)
    if m3:
        text = m3.group(1).strip()
        # Preferences are PERMANENT - core identity
        add_memory(text)
        add_session_memory(f"Preference noted: {text}")
        print(f"\n✨ Got it!")
        speak("Got it — I'll remember that.")
        return True

    # Statements about others: "he/she/they does/do not like X"
    m4 = re.match(r"^(?:he|she|they)\s+(?:does|do)\s+(?:not)?\s+(?:like|love|hate|prefer|enjoy)\s+(.+)$", s, flags=re.I)
    if m4:
        text = m4.group(1).strip()
        # About others - PERMANENT (relationships)
        add_memory(text)
        add_session_memory(f"About others: {text}")
        print(f"\n📝 Noted!")
        speak("Got it — I'll remember that.")
        return True

    # Relationships and people: "I have a friend/brother/sister named X"
    m5 = re.match(r"^i\s+have\s+(?:a\s+)?(?:friend|brother|sister|cousin|best friend|dad|mom|mother|father)\s+(?:named|called)?\s+(.+)$", s, flags=re.I)
    if m5:
        name = m5.group(1).strip()
        # Relationships are PERMANENT
        add_memory(f"friend: {name}")
        add_session_memory(f"Friend/family: {name}")
        print(f"\n👥 Got it!")
        speak(f"Nice — I'll remember you have a friend named {name}.")
        return True

    # General family/relationship intro: "this is my X named Y" or "my X is Y"
    m6 = re.match(r"^(?:this is )?my\s+(?:friend|brother|sister|cousin|best friend|dad|mom|mother|father)\s+(?:is|named)?\s*(.+)$", s, flags=re.I)
    if m6:
        name = m6.group(1).strip()
        # Family are PERMANENT
        add_memory(f"family: {name}")
        add_session_memory(f"Family member: {name}")
        print(f"\n💖 Remembered!")
        speak(f"Got it — I'll remember that.")
        return True

    return False


def init_ai():
    """Initialize Google Generative AI."""
    try:
        genai.configure(api_key=GOOGLE_API_KEY)
        return True
    except Exception as e:
        print(f"❌ Failed to initialize AI: {e}")
        return False


def speak(text: str):
    """Convert text to speech using pyttsx3 or espeak."""
    if not text:
        return
    
    # Try pyttsx3
    if TTS_AVAILABLE:
        try:
            engine = pyttsx3.init()
            engine.say(text)
            engine.runAndWait()
            return
        except Exception as e:
            if not SPEECH_RECOGNITION_AVAILABLE:
                print(f"⚠️  TTS error: {e}")
    
    # Fallback to espeak command
    try:
        subprocess.Popen(["espeak", text])
        return
    except FileNotFoundError:
        pass
    
    # If no TTS available, just skip
    pass


def listen_voice() -> Optional[str]:
    """Listen for voice input using microphone."""
    if not SPEECH_RECOGNITION_AVAILABLE:
        return None
    
    try:
        recognizer = sr.Recognizer()
        with sr.Microphone() as source:
            print("🎤 Listening...")
            recognizer.adjust_for_ambient_noise(source, duration=1)
            audio = recognizer.listen(source, timeout=10)
        
        print("🔄 Recognizing...")
        text = recognizer.recognize_google(audio)
        print(f"You said: {text}")
        return text
    except sr.UnknownValueError:
        print("❌ Could not understand audio")
        return None
    except sr.RequestError as e:
        print(f"❌ Speech recognition error: {e}")
        return None
    except Exception as e:
        print(f"❌ Microphone error: {e}")
        return None



def query_ai(question: str, include_session: bool = True) -> str:
    """Send a question to Google Gemini and return the response.
    
    If include_session=True, prepends recent session context to the question.
    """
    try:
        model = genai.GenerativeModel(MODEL_NAME)
        
        # Prepend session context if available
        prompt = question
        if include_session:
            session_ctx = get_session_context()
            if session_ctx:
                prompt = f"{session_ctx}\n\nCurrent question: {question}"
        
        response = model.generate_content(prompt)
        return response.text
    except Exception as e:
        return f"❌ AI Error: {e}"


def retrieve_relevant_memories(question: str, max_items: int = 5) -> list:
    """Return a list of memories relevant to the question.

    Uses simple substring and word-overlap heuristics.
    """
    mems = list_memories()
    if not mems:
        return []

    q = question.lower()
    matches = []

    # Direct substring match
    for m in mems:
        if q and q in m.get("text", "").lower():
            matches.append(m)

    if matches:
        return matches[:max_items]

    # Word overlap: consider words longer than 3 chars
    words = [w for w in re.findall(r"\w+", q) if len(w) > 3]
    if not words:
        return []

    for m in mems:
        txt = m.get("text", "").lower()
        if any(w in txt for w in words):
            matches.append(m)

    # Deduplicate while preserving order
    seen = set()
    out = []
    for m in matches:
        mid = m.get("id")
        if mid not in seen:
            seen.add(mid)
            out.append(m)
        if len(out) >= max_items:
            break

    return out


def open_url_or_app(target: str) -> bool:
    """Open a URL or launch an application."""
    target = target.strip()
    
    # Check if it's a domain
    if re.match(r"^[\w\-]+\.[\w\.-]+$", target) or target.startswith("http"):
        url = target if target.startswith("http") else f"https://{target}"
        webbrowser.open(url)
        return True
    
    # Map app names to commands
    apps = {
        "firefox": "firefox",
        "chrome": "google-chrome",
        "code": "code",
        "terminal": "gnome-terminal",
        "files": "nautilus",
        "vlc": "vlc",
    }
    
    if target.lower() in apps:
        try:
            subprocess.Popen([apps[target.lower()]])
            return True
        except Exception as e:
            print(f"❌ Failed to open {target}: {e}")
            return False
    
    # Try xdg-open as fallback
    try:
        subprocess.Popen(["xdg-open", target])
        return True
    except Exception as e:
        print(f"❌ Could not open {target}: {e}")
        return False


def wikipedia_search(topic: str) -> str:
    """Search Wikipedia for a topic. Handle disambiguation gracefully."""
    try:
        result = wikipedia.summary(topic, sentences=2)
        return result
    except wikipedia.exceptions.DisambiguationError as e:
        # Disambiguation page - pick the first suggestion or guide user
        if e.options:
            # Try the first suggestion
            try:
                first_option = e.options[0]
                result = wikipedia.summary(first_option, sentences=2)
                return f"(Did you mean '{first_option}'?)\n\n{result}"
            except Exception:
                # If first option fails, return a helpful message
                return f"Multiple results for '{topic}'. Did you mean one of these?\n" + "\n".join(e.options[:5])
        else:
            return f"❌ Ambiguous query. Multiple pages found for '{topic}'."
    except wikipedia.exceptions.PageError:
        return f"❌ No Wikipedia page found for '{topic}'. Try a more specific search."
    except Exception as e:
        # Suppress the BeautifulSoup warning in error message
        error_msg = str(e)
        if "GuessedAtParserWarning" in error_msg or "html.parser" in error_msg:
            return f"❌ Wikipedia search issue (parser warning). Try searching for something more specific."
        return f"❌ Wikipedia error: {error_msg[:100]}"


def set_alarm(time_str: str, message: str = "Alarm!") -> bool:
    """Set an alarm for a specific time (HH:MM)."""
    try:
        hours, minutes = map(int, time_str.split(":"))
        
        # Calculate seconds until alarm time
        now = datetime.datetime.now()
        alarm_time = now.replace(hour=hours, minute=minutes, second=0, microsecond=0)
        
        if alarm_time <= now:
            alarm_time += datetime.timedelta(days=1)
        
        wait_seconds = (alarm_time - now).total_seconds()
        
        def alarm_thread():
            time.sleep(wait_seconds)
            print(f"\n🔔 {message} ({time_str})")
        
        threading.Thread(target=alarm_thread, daemon=True).start()
        return True
    except Exception as e:
        print(f"❌ Alarm error: {e}")
        return False


def show_help():
    """Display help message."""
    help_text = """
╔══════════════════════════════════════════════════════════════╗
║         Advanced AI Assistant - Commands                     ║
╚══════════════════════════════════════════════════════════════╝

BASIC COMMANDS:
    help              - Show this help message
    time              - Show current time
    voice             - Use voice input (if microphone available)
    exit/quit         - Exit the assistant

AI QUERIES:
    <any question>    - Ask Google Gemini AI anything
    Examples:
        > What is Python?
        > How does machine learning work?
        > Tell me a joke

OPEN APPS/URLs:
    open <url>        - Open a URL (e.g., 'open google.com')
    open <app>        - Launch an app (firefox, chrome, code, terminal, files, vlc)
    Examples:
        > open github.com
        > open firefox
        > open code

WIKIPEDIA:
    wikipedia <topic> - Search Wikipedia
    Examples:
        > wikipedia python
        > wikipedia artificial intelligence
    wiki mode         - Toggle automatic Wikipedia routing for factual queries
    wiki on/off       - Enable or disable automatic Wikipedia mode

ALARMS:
    set alarm for HH:MM    - Schedule an alarm
    Examples:
        > set alarm for 14:30
        > set alarm for 09:00

VOICE FEATURES:
    voice             - Activate voice input mode
    speak <text>      - Speak text aloud
    Examples:
        > voice
        > speak hello world

MEMORY:
  remember <text>   - Tell the assistant to remember the given text
  memories          - List all stored memories
  find <keyword>    - Find memories containing the keyword
  forget <index|kw> - Forget a memory by index or keyword
  session           - Show session/temporary memory for this conversation

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""
    print(help_text)
def main():
    """Main assistant loop."""
    parser = argparse.ArgumentParser(description="Advanced AI Assistant")
    parser.add_argument("--debug", action="store_true", help="Enable debug mode")
    parser.add_argument("--voice", action="store_true", help="Enable voice mode by default")
    args = parser.parse_args()
    # allow toggling the AUTO_WIKIPEDIA_MODE flag from inside main()
    global AUTO_WIKIPEDIA_MODE
    
    # Initialize AI
    print("\n" + "╔" + "═"*58 + "╗")
    print("║" + " "*15 + "🤖 AI ASSISTANT" + " "*27 + "║")
    print("╚" + "═"*58 + "╝")
    
    print("\n🚀 Starting up...")
    if not init_ai():
        print("⚠️  AI unavailable (check API key)")
        ai_ready = False
    else:
        print("✅ AI Ready")
        ai_ready = True
    
    voice_mode = args.voice
    if SPEECH_RECOGNITION_AVAILABLE:
        print("✅ Voice input available")
    else:
        print("⚠️  Voice input unavailable")
    
    if TTS_AVAILABLE:
        print("✅ Speaker available")
    else:
        print("⚠️  Speaker unavailable")
    
    print("\n" + "─"*60)
    print("Type 'help' for commands  •  Start chatting!")
    print("─"*60 + "\n")
    
    while True:
        try:
            # Get input (voice or typed)
            if voice_mode and SPEECH_RECOGNITION_AVAILABLE:
                user_input = listen_voice()
                if not user_input:
                    continue
            else:
                user_input = input("> ").strip()
            
            if not user_input:
                continue
            
            # Exit commands
            if user_input.lower() in ("exit", "quit", "bye"):
                speak("Goodbye!")
                print("👋 Goodbye!")
                sys.exit(0)
            
            # Help command
            if user_input.lower() == "help":
                show_help()
                continue
            
            # Voice mode toggle
            if user_input.lower() == "voice":
                if SPEECH_RECOGNITION_AVAILABLE:
                    voice_mode = not voice_mode
                    status = "ON" if voice_mode else "OFF"
                    speak(f"Voice mode {status}")
                    print(f"\n🎤 Voice mode: {status}\n")
                else:
                    print("\n⚠️  Voice input not available\n")
                continue

            # Wikipedia auto-mode toggle commands
            if user_input.lower() in ("wiki mode", "wiki toggle"):
                AUTO_WIKIPEDIA_MODE = not AUTO_WIKIPEDIA_MODE
                status = "ON" if AUTO_WIKIPEDIA_MODE else "OFF"
                print(f"\n🔎 Wikipedia auto-mode: {status}\n")
                continue
            if user_input.lower().startswith("wiki ") and user_input.lower().split()[1] in ("on", "off"):
                arg = user_input.lower().split()[1]
                AUTO_WIKIPEDIA_MODE = (arg == "on")
                status = "ON" if AUTO_WIKIPEDIA_MODE else "OFF"
                print(f"\n🔎 Wikipedia auto-mode set to: {status}\n")
                continue
            
            # Speak command
            if user_input.lower().startswith("speak "):
                text = user_input[6:].strip()
                print(f"\n🔊 {text}")
                speak(text)
                print()
                continue

            # Auto-memorize common phrases (e.g., "remember that ...", "my name is ...")
            if auto_memorize_if_needed(user_input):
                print()
                continue

            # Memory commands
            if user_input.lower().startswith("remember "):
                text = user_input[len("remember "):].strip()
                if text:
                    add_memory(text)
                    print(f"\n✅ Saved!")
                    speak("Got it. I'll remember that.")
                else:
                    print("\n❌ Nothing to save.")
                print()
                continue

            if user_input.lower() in ("memories", "memory", "list memories"):
                mems = list_memories()
                if not mems:
                    print("\n📚 No memories yet. Tell me something about yourself!\n")
                else:
                    print(f"\n📚 Memories ({len(mems)}):")
                    for i, m in enumerate(mems):
                        txt = m.get("text", "")
                        print(f"  {i+1}. {txt}")
                    print()
                continue

            if user_input.lower() in ("session", "session memory"):
                ctx = get_session_context()
                if ctx:
                    print(f"\n💬 Session Context:")
                    print(ctx)
                else:
                    print("\n💬 No session context yet.")
                print()
                continue

            if user_input.lower().startswith("find "):
                q = user_input[5:].strip()
                allm = list_memories()
                results = [(i, m) for i, m in enumerate(allm) if q.lower() in m.get("text", "").lower()]
                if not results:
                    print(f"\n🔍 No memories found for '{q}'\n")
                else:
                    print(f"\n🔍 Found {len(results)} match(es):")
                    for idx, m in results:
                        print(f"  • {m.get('text','')}")
                    print()
                continue

            if user_input.lower().startswith("forget "):
                key = user_input[7:].strip()
                res = forget_memory(key)
                if res is None:
                    print(f"\n❌ No memory found for '{key}'\n")
                elif res is True:
                    print("\n✅ Forgotten!\n")
                else:
                    print(f"\n✅ Removed: {res.get('text','')}\n")
                continue
            
            # Time command
            if user_input.lower() in ("time", "t"):
                current_time = datetime.datetime.now().strftime('%I:%M %p')
                speak(f"The time is {current_time}")
                print(f"\n⏰ {current_time}\n")
                continue
            
            # Open command
            if user_input.lower().startswith("open "):
                target = user_input[5:].strip()
                if open_url_or_app(target):
                    speak(f"Opening {target}")
                    print(f"\n🌐 Opening {target}...\n")
                continue
            
            # Wikipedia command
            if user_input.lower().startswith("wikipedia "):
                topic = user_input[10:].strip()
                print(f"\n📖 Searching '{topic}'...\n")
                result = wikipedia_search(topic)
                print(result)
                speak(result)
                print()
                continue
            
            # Alarm command
            if "set alarm for" in user_input.lower():
                match = re.search(r"(\d{1,2}):(\d{2})", user_input)
                if match:
                    time_str = f"{match.group(1)}:{match.group(2)}"
                    if set_alarm(time_str):
                        speak(f"Alarm set for {time_str}")
                        print(f"\n⏲️  Alarm set for {time_str}\n")
                else:
                    print("\n❌ Invalid format. Use HH:MM (e.g., 14:30)\n")
                continue
            # Auto Wikipedia routing: detect factual queries and route to Wikipedia
            # is_wiki_query() returns None for greetings and conversational inputs
            wiki_topic = is_wiki_query(user_input)
            
            # Only expand short queries to wiki mode if they don't look like greetings
            # (greetings will have is_wiki_query() = None, so we respect that)
            if wiki_topic is None and AUTO_WIKIPEDIA_MODE:
                words = user_input.strip().split()
                # Check if this looks like a greeting or conversational phrase
                is_greeting = (
                    user_input.lower() in ("hi", "hello", "hey", "yo", "howdy") or
                    user_input.lower().startswith(("good ", "how ", "what's ", "how's ")) or
                    "?" not in user_input  # Greetings typically have no question mark
                )
                # Only treat as wiki topic if it's NOT a greeting and is short
                if not is_greeting and 1 <= len(words) <= 6:
                    wiki_topic = user_input.strip()

            if wiki_topic:
                print(f"\n📖 Looking up: {wiki_topic}...\n")
                try:
                    wiki_res = wikipedia_search(wiki_topic)
                    print(wiki_res)
                    speak(wiki_res)
                except Exception as e:
                    print(f"❌ Wikipedia error: {e}")
                continue

            # Default: Query AI (include relevant memories if available)
            if ai_ready:
                # Classify and store this query appropriately
                mem_type = classify_memory_type(user_input)
                add_session_memory(f"User asked: {user_input}")
                
                # Attempt to retrieve relevant memories for this question
                relevant = retrieve_relevant_memories(user_input)
                prompt_text = user_input
                if relevant:
                    # Prepend memories as context to the question (silently, no UI clutter)
                    mem_text = "\n".join([f"- {m.get('text','')}".strip() for m in relevant])
                    prompt_text = f"User memories:\n{mem_text}\n\nQuestion: {user_input}"

                print("\n💭 Thinking...\n")
                response = query_ai(prompt_text)
                print(f"✨ {response}\n")
                
                # Intelligently store AI response based on context
                response_classification = classify_memory_type(response)
                if response_classification == "permanent":
                    add_session_memory(f"AI revealed important info: {response[:100]}...")
                else:
                    add_session_memory(f"AI responded to conversation")
                    
                speak(response[:500])  # Speak first 500 chars
            else:
                print("\n⚠️  AI not available right now.\n")
        
        except KeyboardInterrupt:
            speak("Goodbye!")
            print("\n\n👋 Goodbye!")
            sys.exit(0)
        except Exception as e:
            print(f"❌ Error: {e}")


if __name__ == "__main__":
    main()


