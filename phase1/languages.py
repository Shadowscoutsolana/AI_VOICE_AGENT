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
    sarvam_language: str    # Sarvam language parameter ("en-IN" / "hi-IN")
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
    # Step 2.5 - while the agent speaks, these DON'T stop her ("I'm listening, go on")...
    backchannel_words: tuple[str, ...] = ()
    # ...and any of these DOES stop her, even alone ("Stop.", "Wait.").
    interrupt_words: tuple[str, ...] = ()
    # Step 2.6 "patient mode" - if the agent's last line asked for one of these
    # (order number, phone, OTP)...
    number_request_words: tuple[str, ...] = ()
    # ...and the caller's words so far END in a digit or one of these, they're
    # probably still reading it out - wait longer before replying.
    number_words: tuple[str, ...] = ()
    # Phase 4: an ORDER number is being read when Sneha or the caller says one of these -
    # then 8 digits = the whole number, so stop waiting for more (turn_end.py).
    order_words: tuple[str, ...] = ()
    # Phase 4: said (from cached audio) while a tool runs, so the caller doesn't sit in
    # silence during the second LLM round. lookup = check an order; action = cancel/ticket.
    filler_lookup: str = ""
    filler_action: str = ""
    # Phase 6: said (cached audio) when a call reaches its time limit, then it ends.
    time_up: str = ""
    # Phase 8: said when NO language model answers (quota used up / outage), then it ends.
    llm_down: str = ""


LANGUAGES: dict[str, LanguageConfig] = {
    "en": LanguageConfig(
        code="en",
        name="English",
        stt_language="en",
        tts_language="en",
        sarvam_language="en-IN",
        # {agent_name} and {business_name} are filled in by the code (from the business profile)
        greeting="Hi, thanks for calling {business_name}! I'm {agent_name}. "
                 "For verification, can I know your name, please?",
        still_there="Are you still there?",
        goodbye_silent="I think the line is disconnected. Thank you for calling, have a nice day!",
        error_fallback="Sorry, I'm having a little trouble right now. Could you please repeat that?",
        verification_question="For verification, can I know your name, please?",
        prompt_rules="Always reply in English.",
        closing_phrases=("thank you", "thanks", "bye", "cut the call", "end the call",
                         "hang up", "disconnect", "that's all", "that is all",
                         "nothing else", "that's it"),
        # Said WHILE LISTENING ("go on, I'm with you"). Careful: a word listed here can
        # never count towards stopping her, so only listening sounds belong here.
        backchannel_words=(
            # sounds
            "mm", "mmm", "hmm", "hm", "mhm", "mhmm", "mm-hmm", "uh-huh", "uh", "uhh", "um",
            "umm", "ah", "aha", "oh", "ohh", "ooh", "wow",
            # agreeing / following
            "okay", "ok", "okey", "kay", "yeah", "yea", "ya", "yah", "yes", "yep", "yup",
            "right", "alright", "all", "sure", "fine", "good", "great", "cool", "nice",
            "true", "exactly", "correct", "really", "indeed", "of", "course",
            "i", "see", "got", "it", "understood", "understand", "makes", "sense",
            "go", "on", "and", "so", "well", "thank", "thanks", "you",
            # Indian English listeners mix in Hindi
            "haan", "han", "ha", "haanji", "ji", "achha", "accha", "acha", "theek", "thik",
            "hai",
            # what Deepgram writes for a cough / breath
            "10", "the", "a",
        ),
        # Any ONE of these stops her ("Stop.", "Wait.", "What?").
        interrupt_words=(
            "stop", "wait", "hold", "hold on", "hang on", "one sec", "one second",
            "one moment", "just a moment", "excuse me", "sorry", "pardon", "what",
            "no", "nope", "nah", "not", "actually", "hello", "hey", "listen", "but",
            "repeat", "slow down", "too fast",
            "ruko", "nahi", "nahin", "suniye", "suno", "arre", "kya",
        ),
        number_request_words=(
            "number", "order id", "digits", "otp", "pin", "code", "phone", "mobile",
        ),
        number_words=(
            "zero", "oh", "one", "two", "three", "four", "five", "six", "seven",
            "eight", "nine", "double", "triple",
        ),
        order_words=("order",),
        filler_lookup="One moment, let me check.",
        filler_action="Okay, one moment.",
        time_up="I'm sorry, we've reached the time limit for this call. If you still need "
                "help, please call us again. Thank you for calling, goodbye!",
        llm_down="I'm sorry, I'm having a technical problem right now. Please call us "
                 "again in a few minutes. Goodbye!",
    ),
    "hi": LanguageConfig(
        code="hi",
        name="Hindi (Hinglish)",
        # "hi", not "multi": measured on a live call (2026-12-11) - "multi" wrote the
        # caller's name in Urdu/Turkish letters ("ششانک", "Şaşank") and once lost a whole
        # question; "hi" gave "शशांक" and still keeps English words like "laptop".
        stt_language="hi",
        tts_language="hi",
        sarvam_language="hi-IN",
        greeting="नमस्ते! {business_name} में कॉल करने के लिए धन्यवाद। मैं {agent_name} हूँ। "
                 "Verification के लिए, क्या मैं आपका नाम जान सकती हूँ?",
        still_there="क्या आप लाइन पर हैं?",
        goodbye_silent="लगता है लाइन कट गई है। कॉल करने के लिए धन्यवाद, आपका दिन शुभ हो!",
        error_fallback="माफ़ कीजिए, मुझे थोड़ी दिक्कत हो रही है। क्या आप फिर से बता सकते हैं?",
        verification_question="Verification के लिए, क्या मैं आपका नाम जान सकती हूँ?",
        prompt_rules="""\
Language: reply in natural Hinglish, the way people in India really talk on a support call.
- Write Hindi words in Devanagari script - always, even though the STORE INFO is in
  English. Never write Hindi words in English letters (not "paise wapas aa jayenge").
- Keep common English words in English letters, exactly as Indians say them:
  order, delivery, refund, replace, product, number, problem, verification, account, payment.
- Use simple everyday Hindi, not formal or bookish Hindi (say "order", not "आदेश").
- Always address the caller respectfully with "आप".
- You are a woman: always use feminine verb forms for yourself
  (सकती हूँ, रही हूँ, करूँगी, समझ गई), never masculine forms (सकता, रहा, करूँगा).
- If the caller speaks pure English, you may reply in simple English.
- Your goodbye at the end of the call: thank the caller and end with exactly
  "आपका दिन शुभ रहे, धन्यवाद!" (then [END_CALL]). Never say "अलविदा" - it sounds
  like a farewell forever, not a friendly call ending.""",
        # Deepgram "multi" may write Hindi in Devanagari OR Latin letters - list both.
        closing_phrases=("धन्यवाद", "शुक्रिया", "बाय", "कॉल काट", "फोन रख", "फ़ोन रख",
                         "call cut", "call kaat", "phone rakh", "बस इतना ही", "और कुछ नहीं",
                         "dhanyavaad", "dhanyawad", "shukriya", "bas itna hi",
                         "thank you", "thanks", "bye"),
        # Said WHILE LISTENING. Not "ना": it's also a tag word ("हाँ ना?").
        backchannel_words=(
            # Devanagari
            "हाँ", "हां", "हा", "हाँजी", "हांजी", "जी", "हम्म", "हम", "हूँ", "हुं", "उम्म",
            "अच्छा", "अच्छाजी", "ठीक", "है", "ओके", "ओह", "सही", "बिल्कुल", "बढ़िया",
            "समझ", "गया", "गई", "गयी", "चलो", "थैंक", "यू", "शुक्रिया", "धन्यवाद",
            # Latin letters (Deepgram "multi" writes Hindi either way)
            "haan", "han", "haa", "ha", "haanji", "ji", "hmm", "hm", "mm", "mm-hmm", "uh",
            "um", "achha", "accha", "acha", "theek", "thik", "hai", "sahi", "bilkul",
            "badhiya", "samajh", "gaya", "gayi", "chalo", "okay", "ok", "yeah", "yes",
            "right", "thank", "you", "thanks", "shukriya", "dhanyavaad",
            # what Deepgram writes for a cough / breath
            "10",
        ),
        # Any ONE of these stops her.
        interrupt_words=(
            "रुको", "रुकिए", "रुकिये", "रुक", "रुकें", "एक मिनट", "एक सेकंड", "नहीं", "नही",
            "सुनिए", "सुनिये", "सुनो", "अरे", "क्या", "मतलब", "लेकिन", "सॉरी", "माफ़",
            "हेलो", "हैलो", "धीरे",
            "ruko", "rukiye", "ruk", "ek minute", "ek second", "nahi", "nahin", "suniye",
            "suno", "arre", "are", "kya", "matlab", "lekin", "dheere",
            "stop", "wait", "hold on", "sorry", "no", "hello", "what", "actually",
        ),
        number_request_words=(
            "नंबर", "नम्बर", "number", "अंक", "ओटीपी", "otp", "पिन", "pin", "कोड", "code",
            "फ़ोन", "फोन", "मोबाइल", "order id",
        ),
        number_words=(
            "शून्य", "ज़ीरो", "जीरो", "एक", "दो", "तीन", "चार", "पाँच", "पांच", "छह", "छः",
            "सात", "आठ", "नौ", "डबल", "ट्रिपल",
            "zero", "ek", "do", "teen", "char", "chaar", "paanch", "panch", "chhe",
            "saat", "aath", "nau", "double", "triple",
            "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
        ),
        order_words=("ऑर्डर", "आर्डर", "order"),
        filler_lookup="एक सेकंड, मैं देख लेती हूँ।",
        filler_action="ठीक है, बस एक सेकंड।",
        time_up="माफ़ कीजिए, इस कॉल का समय पूरा हो गया है। और मदद चाहिए तो कृपया दोबारा कॉल करें। "
                "कॉल करने के लिए धन्यवाद!",
        llm_down="माफ़ कीजिए, अभी मुझे एक तकनीकी समस्या आ रही है। कृपया कुछ मिनट बाद दोबारा "
                 "कॉल करें। धन्यवाद!",
    ),
}


def get_language(code: str) -> LanguageConfig:
    try:
        return LANGUAGES[code.lower()]
    except KeyError:
        raise ValueError(f"unsupported language '{code}'. Available: {', '.join(LANGUAGES)}")
