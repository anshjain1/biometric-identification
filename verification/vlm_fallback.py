# import base64
# import json
# import urllib.request
# from pathlib import Path
# import urllib.error

# OLLAMA_URL = "http://localhost:11434/api/chat"
# MODEL_NAME = "qwen3-vl:4b"

# # PROMPT = """
# # You are an expert cattle muzzle biometric verification system.

# # Image 1: TEST IMAGE
# # Image 2: COMPETITOR A
# # Image 3: COMPETITOR B

# # Compare the test image independently with both competitors.

# # Focus on stable biometric characteristics:
# # - Spatial arrangement of muzzle ridges and grooves.
# # - Distinctive ridge structures and branching patterns.
# # - Relative positions of identifiable texture patterns.
# # - Overall spatial organization of the muzzle.

# # IMPORTANT:
# # - The same cattle muzzle can appear different because of
# #   lighting, camera angle, shadows, focus and reflections.
# # - Ignore minor colour, brightness and orientation differences.
# # - Do not require pixel-level similarity.
# # - Do not treat nostril appearance alone as proof of identity.
# # - Prioritize stable ridge and groove arrangements.
# # - Never invent matching features.
# # - Do not force a match.
# # - Do not provide extended internal reasoning.
# # - Perform the comparison and return the final decision directly.
# # - Keep the response concise.

# # DECISION:
# # A: Competitor A matches.
# # B: Competitor B matches.
# # NEITHER: Neither competitor matches convincingly.
# # NOT_SURE: Insufficient visual evidence.

# # Return only valid JSON:

# # {
# #     "decision": "A",
# #     "reason": "One short sentence explaining the comparison."
# # }

# # Decision must be exactly: A, B, NEITHER, NOT_SURE.

# # """
# PROMPT = """
# You are a cattle identity verification system.

# INPUT:
# - Image 1: Test image.
# - Image 2: Candidate A.
# - Image 3: Candidate B.

# TASK:
# Determine whether Image 1 shows the same cattle as Candidate A, Candidate B, or neither.

# COMPARE VISIBLE FEATURES:
# 1. Overall face shape and facial structure.
# 2. Muzzle texture and prominent pattern arrangement.
# 3. Nose, forehead, and visible facial markings.
# 4. Distinctive similarities and differences in the overall appearance.

# RULES:
# - Compare each candidate independently with Image 1.
# - Allow reasonable differences in lighting, angle, and image quality.
# - Ignore minor lighting-related colour changes, but consider major differences.
# - Give more importance to distinctive matching features than general resemblance.
# - Do not invent features or force a match.
# - Choose NOT_SURE if evidence is insufficient.

# DECISIONS:
# A = Candidate A is the same cattle.
# B = Candidate B is the same cattle.
# NEITHER = Neither candidate matches.
# NOT_SURE = Cannot determine confidently.

# Return exactly one JSON object with a short reason. Do not provide analysis or additional text.

# {"decision":"A","reason":"Brief comparison of visible features."}
# """

# import io
# from PIL import Image


# def encode_image(image_path):

#     image_path = Path(image_path)

#     if not image_path.is_file():
#         raise FileNotFoundError(
#             f"Image not found: {image_path}"
#         )

#     with Image.open(image_path) as image:

#         image = image.convert("RGB")

#         # Preserve aspect ratio.
#         image.thumbnail((896, 896))

#         buffer = io.BytesIO()

#         image.save(
#             buffer,
#             format="JPEG",
#             quality=90
#         )

#         return base64.b64encode(
#             buffer.getvalue()
#         ).decode("utf-8")
# # def encode_image(image_path):

# #     image_path = Path(image_path)

# #     if not image_path.is_file():
# #         raise FileNotFoundError(
# #             f"Image not found: {image_path}"
# #         )

# #     return base64.b64encode(
# #         image_path.read_bytes()
# #     ).decode("utf-8")


# def compare_candidates(
#     query_image_path,
#     competitor_a_path,
#     competitor_b_path,
# ):
#     """
#     Compare a test muzzle image against two candidate references.
#     """

#     images = [
#         encode_image(query_image_path),
#         encode_image(competitor_a_path),
#         encode_image(competitor_b_path),
#     ]

#     payload = {
#         "model": MODEL_NAME,

#         "messages": [
#             {
#                 "role": "user",
#                 "content": PROMPT,
#                 "images": images,
#             }
#         ],

#         "format": "json",

#         "stream": False,

#         # "think": False,

#         # "options": {
#         #     "temperature": 0,
#         #     "num_predict": 1024,
#         #     "num_ctx": 6144,
#         # },
#         "think": True,

#         "options": {
#             "temperature": 0,
#             "num_predict": 15000, #1536
#             "num_ctx": 4096, #4096
#         },
#     }


#     request = urllib.request.Request(
#         OLLAMA_URL,
#         data=json.dumps(payload).encode("utf-8"),
#         headers={
#             "Content-Type": "application/json"
#         },
#         method="POST",
#     )

#     # --------------------------------------------------------
#     # CALL OLLAMA
#     # --------------------------------------------------------

#     try:

#         with urllib.request.urlopen(
#             request,
#             timeout=300,
#         ) as response:

#             raw_response = response.read().decode("utf-8")

#             if not raw_response.strip():
#                 raise RuntimeError(
#                     "Ollama returned an empty HTTP response."
#                 )

#             result = json.loads(raw_response)
#     except urllib.error.HTTPError as error:

#         error_body = error.read().decode(
#             "utf-8",
#             errors="replace"
#         )

#         raise RuntimeError(
#             f"Ollama HTTP Error {error.code}: {error_body}"
#         ) from error

#     except Exception as error:

#         raise RuntimeError(
#             f"Ollama VLM request failed: {error}"
#     ) from error
#     # --------------------------------------------------------
#     # DIAGNOSTICS
#     # --------------------------------------------------------

#     message = result.get("message", {})

#     content = message.get("content", "")
#     thinking = message.get("thinking", "")

#     print("\n========== OLLAMA DIAGNOSTICS ==========")

#     print("Model:", result.get("model"))
#     print("Done:", result.get("done"))
#     print("Done reason:", result.get("done_reason"))
#     print("Prompt tokens:", result.get("prompt_eval_count"))
#     print("Generated tokens:", result.get("eval_count"))

#     print("\nMessage content:")
#     print(repr(content))

#     print("\nMessage thinking:")
#     print(repr(thinking))

#     print("========================================\n")

#     # --------------------------------------------------------
#     # CHECK RESPONSE
#     # --------------------------------------------------------

#     if not content or not content.strip():

#         raise ValueError(
#             "Qwen3-VL returned empty message content. "
#             "Check the diagnostics above. "
#             "The model may have stopped during thinking "
#             "without producing a final answer."
#         )

#     # --------------------------------------------------------
#     # PARSE JSON
#     # --------------------------------------------------------

#     try:

#         output = json.loads(content)

#     except json.JSONDecodeError as error:

#         raise ValueError(
#             f"VLM returned invalid JSON: {content}"
#         ) from error

#     if not isinstance(output, dict):

#         raise ValueError(
#             f"Expected a JSON object, received: {type(output).__name__}"
#         )

#     # --------------------------------------------------------
#     # VALIDATE DECISION
#     # --------------------------------------------------------

#     decision = str(
#         output.get("decision", "")
#     ).strip().upper()

#     allowed_decisions = {
#         "A",
#         "B",
#         "NEITHER",
#         "NOT_SURE",
#     }

#     if decision not in allowed_decisions:

#         raise ValueError(
#             f"Invalid VLM decision: {decision}"
#         )

#     reason = str(
#         output.get("reason", "")
#     ).strip()

#     # --------------------------------------------------------
#     # FINAL RESULT
#     # --------------------------------------------------------

#     return {
#         "decision": decision,
#         "reason": reason,
#         "model": MODEL_NAME,
#     }


import base64
import io
import json
import time
import urllib.request
import urllib.error

from pathlib import Path
from PIL import Image


OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL_NAME = "qwen3-vl:4b"

MAX_ATTEMPTS = 1

GENERATION_LIMITS = [4096]

PROMPT = """
You are comparing cattle images for identity verification.

Image 1: Test cattle.
Image 2: Candidate A.
Image 3: Candidate B.

Determine whether Image 1 shows the same cattle as Candidate A or Candidate B.

Compare:
1. Overall muzzle appearance and ridge patterns.
2. Distinctive nose features.
3. Visible facial markings/patches and structure.
4. Significant color changes.

Focus on similarities that can help distinguish individual cattle.
Allow for differences caused by lighting and camera angle.

Choose exactly one:
A = Image 1 matches Candidate A.
B = Image 1 matches Candidate B.
NEITHER = Neither candidate matches.
NOT_SURE = The images do not provide sufficient evidence.

Do not force a match.

Return only a JSON object with these two keys:
"decision" and "reason".

Keep the reason to one short sentence.

"""


# ============================================================
# IMAGE ENCODING
# ============================================================

def encode_image(image_path):

    image_path = Path(image_path)

    if not image_path.is_file():
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    with Image.open(image_path) as image:

        image = image.convert("RGB")

        image.thumbnail((896, 896))

        buffer = io.BytesIO()

        image.save(
            buffer,
            format="JPEG",
            quality=90
        )

        return base64.b64encode(
            buffer.getvalue()
        ).decode("utf-8")


# ============================================================
# JSON RESPONSE VALIDATION
# ============================================================

def validate_response(content):

    if not content or not content.strip():
        raise ValueError("Empty VLM response")

    output = json.loads(content)

    if not isinstance(output, dict):
        raise ValueError("Response is not a JSON object")

    decision = str(
        output.get("decision", "")
    ).strip().upper()

    allowed_decisions = {
        "A",
        "B",
        "NEITHER",
        "NOT_SURE"
    }

    if decision not in allowed_decisions:
        raise ValueError(
            f"Invalid decision: {decision}"
        )

    reason = str(
        output.get("reason", "")
    ).strip()

    if not reason:
        reason = "No explanation provided."

    return {
        "decision": decision,
        "reason": reason
    }


# ============================================================
# OLLAMA REQUEST
# ============================================================

def call_ollama(images, num_predict):

    payload = {

        "model": MODEL_NAME,

        "messages": [
            {
                "role": "user",
                "content": PROMPT,
                "images": images
            }
        ],

        "format": "json",

        "stream": False,

        "think": False,

        "options": {

            "temperature": 0,

            "num_predict": num_predict,

            "num_ctx": 8192
        }
    }

    request = urllib.request.Request(

        OLLAMA_URL,

        data=json.dumps(payload).encode("utf-8"),

        headers={
            "Content-Type": "application/json"
        },

        method="POST"
    )

    with urllib.request.urlopen(
        request,
        timeout=600
    ) as response:

        raw_response = response.read().decode("utf-8")

        if not raw_response.strip():
            raise RuntimeError(
                "Ollama returned an empty HTTP response."
            )

        return json.loads(raw_response)


# ============================================================
# MAIN VLM COMPARISON
# ============================================================

def compare_candidates(
    query_image_path,
    competitor_a_path,
    competitor_b_path
):

    print("\n========== VLM COMPARISON ==========")

    print("Test image:", query_image_path)
    print("Candidate A:", competitor_a_path)
    print("Candidate B:", competitor_b_path)

    # Encode all three images only once.

    images = [
        encode_image(query_image_path),
        encode_image(competitor_a_path),
        encode_image(competitor_b_path)
    ]

    last_error = None

    # --------------------------------------------------------
    # AUTOMATIC RETRIES
    # --------------------------------------------------------

    for attempt in range(MAX_ATTEMPTS):

        num_predict = GENERATION_LIMITS[attempt]

        print(
            f"\nVLM attempt {attempt + 1}/{MAX_ATTEMPTS}"
        )

        print("Generation limit:", num_predict)

        try:

            result = call_ollama(
                images,
                num_predict
            )

            message = result.get("message", {})

            content = message.get("content", "")

            thinking = message.get("thinking", "")

            print("\n========== OLLAMA DIAGNOSTICS ==========")

            print("Model:", result.get("model"))

            print("Done:", result.get("done"))

            print("Done reason:", result.get("done_reason"))

            print(
                "Prompt tokens:",
                result.get("prompt_eval_count")
            )

            print(
                "Generated tokens:",
                result.get("eval_count")
            )

            print("Message content:", repr(content))

            print("Thinking length:", len(thinking))

            print("========================================")

            # ------------------------------------------------
            # CHECK GENERATION COMPLETION
            # ------------------------------------------------

            if not content or not content.strip():

                last_error = (
                    "Empty final response. "
                    f"Done reason: {result.get('done_reason')}"
                )

                print("WARNING:", last_error)

                continue

            # ------------------------------------------------
            # VALIDATE JSON
            # ------------------------------------------------

            try:

                output = validate_response(content)

            except (ValueError, json.JSONDecodeError) as error:

                last_error = str(error)

                print("Invalid response:", last_error)

                continue

            # ------------------------------------------------
            # SUCCESS
            # ------------------------------------------------

            print("\n========== FINAL VLM RESULT ==========")

            print("Decision:", output["decision"])

            print("Reason:", output["reason"])

            print("Status: completed")

            print("======================================\n")

            return {

                "decision": output["decision"],

                "reason": output["reason"],

                "model": MODEL_NAME,

                "status": "completed",

                "attempts": attempt + 1
            }

        except urllib.error.HTTPError as error:

            error_body = error.read().decode(
                "utf-8",
                errors="replace"
            )

            last_error = (
                f"HTTP {error.code}: {error_body}"
            )

            print("Ollama HTTP error:", last_error)

        except Exception as error:

            last_error = str(error)

            print("VLM error:", last_error)

        if attempt < MAX_ATTEMPTS - 1:

            print("Retrying...")

            time.sleep(2)

    # --------------------------------------------------------
    # ALL ATTEMPTS FAILED
    # --------------------------------------------------------

    print("\nWARNING: VLM could not produce a valid decision.")

    print("Last error:", last_error)

    print("Returning NOT_SURE.")

    print("======================================\n")

    return {

        "decision": "NOT_SURE",

        "reason": (
            "VLM could not produce a valid final response: "
            f"{last_error}"
        ),

        "model": MODEL_NAME,

        "status": "incomplete",

        "attempts": MAX_ATTEMPTS
    }



















# import base64
# import json
# import urllib.request
# from pathlib import Path


# OLLAMA_URL = "http://localhost:11434/api/chat"
# MODEL_NAME = "qwen3-vl:4b"

# PROMPT = """
# You are an expert cattle muzzle biometric verification system.

# Image 1: TEST IMAGE
# Image 2: COMPETITOR A
# Image 3: COMPETITOR B

# Compare the test image independently with both competitors.

# Focus on stable biometric characteristics:
# - Spatial arrangement of muzzle ridges and grooves.
# - Distinctive ridge structures and branching patterns.
# - Relative positions of identifiable texture patterns.
# - Overall spatial organization of the muzzle.

# IMPORTANT:
# - The same cattle muzzle can appear different because of
#   lighting, camera angle, shadows, focus and reflections.
# - Ignore minor colour, brightness and orientation differences.
# - Do not require pixel-level similarity.
# - Do not treat nostril appearance alone as proof of identity.
# - Prioritize stable ridge and groove arrangements.
# - Never invent matching features.
# - Do not force a match.
# -Do not generate a detailed reasoning process to avoid wasting tokens.

# DECISION:
# A: Competitor A matches.
# B: Competitor B matches.
# NEITHER: Neither competitor matches convincingly.
# NOT_SURE: Insufficient visual evidence.

# Return only valid JSON:

# {
#     "decision": "A",
#     "reason": "One short sentence explaining the comparison."
# }

# Decision must be exactly: A, B, NEITHER, NOT_SURE.

# """



# def encode_image(image_path):

#     image_path = Path(image_path)

#     if not image_path.is_file():
#         raise FileNotFoundError(
#             f"Image not found: {image_path}"
#         )

#     return base64.b64encode(
#         image_path.read_bytes()
#     ).decode("utf-8")


# def compare_candidates(
#     query_image_path,
#     competitor_a_path,
#     competitor_b_path,
# ):
#     """
#     Compare a test muzzle image against two candidate references.
#     """

#     images = [
#         encode_image(query_image_path),
#         encode_image(competitor_a_path),
#         encode_image(competitor_b_path),
#     ]

#     payload = {
#         "model": MODEL_NAME,

#         "messages": [
#             {
#                 "role": "user",
#                 "content": PROMPT,
#                 "images": images,
#             }
#         ],

#         "format": "json",

#         "stream": False,

#         # "think": False,

#         # "options": {
#         #     "temperature": 0,
#         #     "num_predict": 1024,
#         #     "num_ctx": 6144,
#         # },
#         "think": True,

#         "options": {
#             "temperature": 0,
#             "num_predict": 1536,
#             "num_ctx": 4096,
#         },
#     }


#     request = urllib.request.Request(
#         OLLAMA_URL,
#         data=json.dumps(payload).encode("utf-8"),
#         headers={
#             "Content-Type": "application/json"
#         },
#         method="POST",
#     )

#     # --------------------------------------------------------
#     # CALL OLLAMA
#     # --------------------------------------------------------

#     try:

#         with urllib.request.urlopen(
#             request,
#             timeout=300,
#         ) as response:

#             raw_response = response.read().decode("utf-8")

#             if not raw_response.strip():
#                 raise RuntimeError(
#                     "Ollama returned an empty HTTP response."
#                 )

#             result = json.loads(raw_response)

#     except Exception as error:

#         raise RuntimeError(
#             f"Ollama VLM request failed: {error}"
#         ) from error

#     # --------------------------------------------------------
#     # DIAGNOSTICS
#     # --------------------------------------------------------

#     message = result.get("message", {})

#     content = message.get("content", "")
#     thinking = message.get("thinking", "")

#     print("\n========== OLLAMA DIAGNOSTICS ==========")

#     print("Model:", result.get("model"))
#     print("Done:", result.get("done"))
#     print("Done reason:", result.get("done_reason"))
#     print("Prompt tokens:", result.get("prompt_eval_count"))
#     print("Generated tokens:", result.get("eval_count"))

#     print("\nMessage content:")
#     print(repr(content))

#     print("\nMessage thinking:")
#     print(repr(thinking))

#     print("========================================\n")

#     # --------------------------------------------------------
#     # CHECK RESPONSE
#     # --------------------------------------------------------

#     if not content or not content.strip():

#         raise ValueError(
#             "Qwen3-VL returned empty message content. "
#             "Check the diagnostics above. "
#             "The model may have stopped during thinking "
#             "without producing a final answer."
#         )

#     # --------------------------------------------------------
#     # PARSE JSON
#     # --------------------------------------------------------

#     try:

#         output = json.loads(content)

#     except json.JSONDecodeError as error:

#         raise ValueError(
#             f"VLM returned invalid JSON: {content}"
#         ) from error

#     if not isinstance(output, dict):

#         raise ValueError(
#             f"Expected a JSON object, received: {type(output).__name__}"
#         )

#     # --------------------------------------------------------
#     # VALIDATE DECISION
#     # --------------------------------------------------------

#     decision = str(
#         output.get("decision", "")
#     ).strip().upper()

#     allowed_decisions = {
#         "A",
#         "B",
#         "NEITHER",
#         "NOT_SURE",
#     }

#     if decision not in allowed_decisions:

#         raise ValueError(
#             f"Invalid VLM decision: {decision}"
#         )

#     reason = str(
#         output.get("reason", "")
#     ).strip()

#     # --------------------------------------------------------
#     # FINAL RESULT
#     # --------------------------------------------------------

#     return {
#         "decision": decision,
#         "reason": reason,
#         "model": MODEL_NAME,
#     }
