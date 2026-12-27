
import json
import html
import urllib.request
import urllib.error
import urllib.parse


SUPPORTED_LANGUAGES = {
    "te": "Telugu",
    "hi": "Hindi",
    "kn": "Kannada"
}


def translate_text(
    text,
    target,
    provider="MyMemory",
    url="https://libretranslate.com",
    api_key="",
    microsoft_key="",
    region="",
    email=""
):
    """
    Translate English text into Telugu, Hindi or Kannada.

    Providers:
    - MyMemory: No API key required.
    - LibreTranslate: API key may be required.
    - Microsoft Translator: API key required.
    """

    if not isinstance(text, str):
        raise TypeError("Text must be a string.")

    if target not in SUPPORTED_LANGUAGES:
        raise ValueError(
            "Target must be 'te', 'hi' or 'kn'."
        )

    if not text.strip():
        return ""

    if provider == "MyMemory":

        params = {
            "q": text,
            "langpair": f"en|{target}"
        }

        if email:
            params["de"] = email

        endpoint = (
            "https://api.mymemory.translated.net/get?"
            + urllib.parse.urlencode(params)
        )

        request = urllib.request.Request(
            endpoint,
            headers={
                "User-Agent": "RobustSpeechRecognition/1.0"
            },
            method="GET"
        )

    elif provider == "LibreTranslate":

        endpoint = url.rstrip("/")

        if not endpoint.endswith("/translate"):
            endpoint += "/translate"

        payload = {
            "q": text,
            "source": "en",
            "target": target,
            "format": "text"
        }

        if api_key:
            payload["api_key"] = api_key

        request = urllib.request.Request(
            endpoint,
            data=json.dumps(
                payload,
                ensure_ascii=False
            ).encode("utf-8"),
            headers={
                "Content-Type": "application/json"
            },
            method="POST"
        )

    elif provider == "Microsoft Translator":

        if not microsoft_key:
            raise RuntimeError(
                "Microsoft Translator requires an API key."
            )

        query = urllib.parse.urlencode({
            "api-version": "3.0",
            "from": "en",
            "to": target
        })

        endpoint = (
            "https://api.cognitive.microsofttranslator.com/translate?"
            + query
        )

        payload = [{"text": text}]

        headers = {
            "Content-Type": "application/json",
            "Ocp-Apim-Subscription-Key": microsoft_key
        }

        if region:
            headers["Ocp-Apim-Subscription-Region"] = region

        request = urllib.request.Request(
            endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST"
        )

    else:
        raise ValueError(
            f"Unknown translation provider: {provider}"
        )

    try:
        with urllib.request.urlopen(
            request,
            timeout=30
        ) as response:

            data = json.loads(
                response.read().decode("utf-8")
            )

        if provider == "MyMemory":

            status = data.get("responseStatus")

            if status != 200:
                raise RuntimeError(
                    data.get(
                        "responseDetails",
                        "MyMemory translation failed."
                    )
                )

            translated = (
                data.get("responseData", {})
                .get("translatedText")
            )

            if isinstance(translated, str):
                translated = html.unescape(translated)

        elif provider == "LibreTranslate":
            translated = data.get("translatedText")

        else:
            translated = (
                data[0]["translations"][0]["text"]
            )

        if (
            not isinstance(translated, str)
            or not translated.strip()
        ):
            raise RuntimeError(
                "Provider returned an empty translation."
            )

        return translated

    except urllib.error.HTTPError as exc:

        if exc.code == 401:
            message = "Authentication failed. Check your API key."
        elif exc.code == 403:
            message = "Access denied by the translation provider."
        elif exc.code == 429:
            message = "Daily limit or rate limit exceeded."
        else:
            message = f"HTTP error {exc.code}."

        raise RuntimeError(
            f"{provider} translation failed: {message}"
        ) from exc

    except urllib.error.URLError as exc:
        raise RuntimeError(
            f"Network error: {exc.reason}"
        ) from exc

    except (TimeoutError, KeyError, IndexError, ValueError) as exc:
        raise RuntimeError(
            f"{provider} translation failed: "
            f"{type(exc).__name__}: {exc}"
        ) from exc
