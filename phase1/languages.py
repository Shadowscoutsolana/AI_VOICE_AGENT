"""
languages.py - Phase 1, Step 1.6: everything that changes between languages, in ONE place.

The caller picks a language in the platform BEFORE the call connects; the agent receives
it as a parameter (e.g. language="hi") and looks up its settings here. The rest of the
code never contains English or Hindi text directly - so adding another language
(Tamil, Marathi, ...) means adding one entry below.

Why "multi" for Hindi STT: Indian callers mix English words into Hindi ("mera order
cancel karna hai"). Deepgram's multilingual mode handles that code-switching.

Why feminine forms: Hindi verbs change with the SPEAKER's gender. Our voice (Sneha)
is female, so she must say "सकती हूँ", never "सकता हूँ" - a male form from a female
voice sounds wrong to every Hindi speaker. English doesn't have this problem.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class LanguageConfig:
    code: str               # what the platform sends: "en" / "hi"
    name: str
    stt_language: str       # Deepgram language parameter
    tts_language: str       # Cartesia language parameter
    # Fixed phrases spoken by CODE (instant, always on-script)
    greeting: str
    still_there: str
    goodbye_silent: str
    error_fallback: str
    # The exact verification question the LLM must use
    verification_question: str
    # Extra instructions added to the system prompt
    prompt_rules: str
    # Words that mean the CALLER is closing the call ("thank you", "bye").
    # If the agent says goodbye right after these, it hangs up at once (Phase 2).
    closing_phrases: tuple[str, ...] = ()


LANGUAGES: dict[str, LanguageConfig] = {
    "en": LanguageConfig(
        code="en",
        name="English",
        stt_language="en",
        tts_language="en",
        greeting="Hello! Thanks for calling. For verification, can I know your name?",
        still_there="Are you still there?",
        goodbye_silent="It seems we've lost the connection. Thank you for calling, goodbye!",
        error_fallback="Sorry, I'm having a little trouble right now. Could you please repeat that?",
        verification_question="Could I get your name first, please?",
        prompt_rules="Always reply in English.",
        closing_phrases=("thank you", "thanks", "bye", "that's all", "that is all",
                         "nothing else", "that's it"),
    ),
    "hi": LanguageConfig(
        code="hi",
        name="Hindi (Hinglish)",
        stt_language="multi",
        tts_language="hi",
        greeting="नमस्ते! कॉल करने के लिए धन्यवाद। Verification के लिए, क्या मैं आपका नाम जान सकती हूँ?",
        still_there="क्या आप लाइन पर हैं?",
        goodbye_silent="लगता है कनेक्शन टूट गया है। कॉल करने के लिए धन्यवाद, नमस्ते!",
        error_fallback="माफ़ कीजिए, मुझे थोड़ी दिक्कत हो रही है। क्या आप फिर से बता सकते हैं?",
        verification_question="Verification के लिए, क्या मैं आपका नाम जान सकती हूँ?",
        prompt_rules="""\
Language: reply in natural Hinglish, the way people in India really talk on a support call.
- Write Hindi words in Devanagari script.
- Keep common English words in English letters, exactly as Indians say them:
  order, delivery, refund, replace, product, number, problem, verification, account, payment.
- Use simple everyday Hindi, not formal or bookish Hindi (say "order", not "आदेश").
- Always address the caller respectfully with "आप".
- You are a woman: always use feminine verb forms for yourself
  (सकती हूँ, रही हूँ, करूँगी, समझ गई), never masculine forms (सकता, रहा, करूँगा).
- If the caller speaks pure English, you may reply in simple English.""",
        # Deepgram "multi" may write Hindi in Devanagari OR Latin letters - list both.
        closing_phrases=("धन्यवाद", "शुक्रिया", "बाय", "बस इतना ही", "और कुछ नहीं",
                         "dhanyavaad", "dhanyawad", "shukriya", "bas itna hi",
                         "thank you", "thanks", "bye"),
    ),
}


def get_language(code: str) -> LanguageConfig:
    try:
        return LANGUAGES[code.lower()]
    except KeyError:
        raise ValueError(f"unsupported language '{code}'. Available: {', '.join(LANGUAGES)}")
