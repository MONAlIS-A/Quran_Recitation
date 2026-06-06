import asyncio
import json
import logging
import struct
import io
import wave
import re
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
import speech_recognition as sr

# Set up logging for premium developer visibility
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("QuranRecitationAI")

app = FastAPI(
    title="Qari24/7 Quran Recitation AI Detection Engine",
    description="FastAPI WebSocket Service for real-time speech assessment and Quranic recitation error detection."
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

def calculate_rms(chunk: bytes) -> float:
    """Calculate the Root Mean Square (RMS) energy of raw 16-bit signed PCM audio bytes."""
    if not chunk:
        return 0.0
    count = len(chunk) // 2
    if count == 0:
        return 0.0
    try:
        # Unpack as little-endian signed 16-bit short integers ('h')
        samples = struct.unpack(f"<{count}h", chunk)
        sum_squares = sum(s * s for s in samples)
        return (sum_squares / count) ** 0.5
    except Exception:
        return 0.0

def normalize_arabic_text(text: str) -> str:
    """Normalize Arabic text by removing diacritics (tashkeel) and standardizing spelling variations."""
    if not text:
        return ""
    # Strip Tashkeel (Fathah, Dammah, Kasrah, Shaddah, Sukun, Superscript Alef, etc.)
    tashkeel_pattern = re.compile(r"[\u064B-\u0652\u0653\u0654\u0655\u0670]")
    text = re.sub(tashkeel_pattern, "", text)
    
    # Normalize different spelling shapes
    text = re.sub(r"[إأآٱ]", "ا", text) # Normalize Alifs
    text = re.sub(r"ى", "ي", text)       # Normalize Alif Maqsurah to Ya
    text = re.sub(r"ة", "ه", text)       # Normalize Ta Marbutah to Ha
    
    # Remove standard punctuation and symbols (retain standard word characters and spaces)
    text = re.sub(r"[^\w\s]", "", text)
    return text.strip()

def get_levenshtein_distance(s1: str, s2: str) -> int:
    """Calculate the Levenshtein distance between two strings."""
    if len(s1) < len(s2):
        return get_levenshtein_distance(s2, s1)
    if len(s2) == 0:
        return len(s1)
    
    previous_row = range(len(s2) + 1)
    for i, c1 in enumerate(s1):
        current_row = [i + 1]
        for j, c2 in enumerate(s2):
            insertions = previous_row[j + 1] + 1
            deletions = current_row[j] + 1
            substitutions = previous_row[j] + (c1 != c2)
            current_row.append(min(insertions, deletions, substitutions))
        previous_row = current_row
        
    return previous_row[-1]

def is_similar(w1: str, w2: str) -> bool:
    """Check if two Arabic words are phonetically or visually similar."""
    w1_clean = normalize_arabic_text(w1)
    w2_clean = normalize_arabic_text(w2)
    if not w1_clean or not w2_clean:
        return False
    if w1_clean == w2_clean:
        return True
    dist = get_levenshtein_distance(w1_clean, w2_clean)
    # If the word is short, require exact match. If longer, allow 1 character difference.
    if len(w1_clean) <= 3:
        return dist == 0
    return dist <= 1

def align_spoken_to_expected(expected_words: list, spoken_text: str, starting_index: int = 0) -> list:
    """
    Aligns a transcription of spoken words with the expected Quranic words of an Ayah.
    Returns a list of tuples: (expected_word_index, status)
    """
    spoken_words = [w for w in spoken_text.split() if w]
    if not spoken_words:
        return []
    
    results = []
    current_spk_idx = 0
    
    # Iterate through expected words starting from our last matched position
    for i in range(starting_index, len(expected_words)):
        w_exp = expected_words[i]
        
        # Look ahead up to 3 spoken words to find a match for this expected word
        matched = False
        lookahead_limit = min(3, len(spoken_words) - current_spk_idx)
        for lookahead in range(lookahead_limit):
            w_spk = spoken_words[current_spk_idx + lookahead]
            if is_similar(w_exp, w_spk):
                results.append((i, "correct"))
                current_spk_idx += lookahead + 1
                matched = True
                break
                
        if matched:
            continue
            
        # If expected word was not matched, evaluate the current active spoken word for mistake details
        if current_spk_idx < len(spoken_words):
            w_spk = spoken_words[current_spk_idx]
            w_exp_clean = normalize_arabic_text(w_exp)
            w_spk_clean = normalize_arabic_text(w_spk)
            
            dist = get_levenshtein_distance(w_exp_clean, w_spk_clean)
            if dist <= 2:
                results.append((i, "minor_mistake"))
                current_spk_idx += 1
            else:
                results.append((i, "major_mistake"))
                
                # Check if the current spoken word matches a future expected word.
                # If it does, we shouldn't consume it, because the user just skipped the current expected word.
                # If it doesn't, it's just garbage/wrong, so we should consume it.
                future_match = False
                for future_i in range(i + 1, min(i + 4, len(expected_words))):
                    if is_similar(expected_words[future_i], w_spk):
                        future_match = True
                        break
                        
                if not future_match:
                    current_spk_idx += 1
        else:
            # Spoken words exhausted (user paused before reciting these remaining expected words)
            break
            
    return results

def transcribe_pcm_chunk(pcm_data: bytes, sample_rate: int = 16000) -> str:
    """Convert raw 16kHz PCM bytes into an in-memory WAV file and transcribe using Google Web ASR."""
    if not pcm_data or len(pcm_data) < 3200: # Less than 100ms of audio, ignore
        return ""
    
    try:
        # 1. Create a WAV file in memory
        wav_io = io.BytesIO()
        with wave.open(wav_io, "wb") as wav_file:
            wav_file.setnchannels(1)     # Mono
            wav_file.setsampwidth(2)     # 16-bit PCM (2 bytes)
            wav_file.setframerate(sample_rate)
            wav_file.writeframes(pcm_data)
            
        wav_io.seek(0)
        
        # 2. Recognize using SpeechRecognition
        recognizer = sr.Recognizer()
        with sr.AudioFile(wav_io) as source:
            audio = recognizer.record(source)
        
        # Transcribe using Google Web Speech API with Arabic (Saudi Arabia) language model
        text = recognizer.recognize_google(audio, language="ar-SA")
        return text
    except sr.UnknownValueError:
        # Google Speech Recognition could not understand audio (noise, song, or silent mumble)
        logger.info("ASR could not understand speech chunk (possibly noise, music, or unrelated sounds).")
        return "[UNRECOGNIZED]"
    except sr.RequestError as e:
        logger.error(f"Google ASR Service request failed: {e}")
        return ""
    except Exception as e:
        logger.error(f"Error during ASR transcription: {e}")
        return ""

@app.get("/api/prepare-surah/{surah_number}")
def prepare_surah(surah_number: int):
    return {"status": "ready"}

@app.get("/")
def read_root():
    return {
        "status": "active",
        "service": "Quran Recitation AI Detection Engine",
        "version": "2.0.0",
        "description": "Connect to ws://localhost:8000/recitation-stream to stream PCM 16kHz audio for real-time speech-to-text Quranic assessments."
    }

@app.websocket("/recitation-stream")
async def recitation_stream(websocket: WebSocket):
    await websocket.accept()
    logger.info("New WebSocket connection accepted.")
    
    session_active = True
    surah_num = None
    ayah_num = None
    ayah_text = ""
    full_surah_ayahs = []
    
    # Active voice indicator based on real-time microphone RMS energy
    is_speaking = False
    
    # Adaptive VAD calibration variables
    calibration_frames = []
    calibration_limit = 8  # Reduced to 8 frames (~500ms) for ultra-fast setup
    noise_floor = 0.0
    speech_threshold = 400.0
    calibrated = False
    
    # Multi-Ayah recitation tracking states
    current_ayah_idx = 0
    current_word_idx = 0
    
    # Audio buffer to accumulate vocal speech chunks for ASR segmenting
    audio_buffer = bytearray()
    silence_count = 0
    last_partial_buffer_len = 0

    async def process_speech_segment(pcm_data: bytes, target_ayah_idx: int, target_word_idx: int, is_final: bool = True):
        nonlocal current_ayah_idx, current_word_idx, full_surah_ayahs, websocket, session_active
        if not session_active or not full_surah_ayahs or target_ayah_idx >= len(full_surah_ayahs):
            return
            
        logger.info(f"Processing speech segment: {len(pcm_data)} bytes... (is_final={is_final})")
        
        # 1. Non-blocking Google ASR transcription call using asyncio.to_thread
        transcribed_text = await asyncio.to_thread(transcribe_pcm_chunk, pcm_data)
        logger.info(f"ASR transcription output (is_final={is_final}): '{transcribed_text}'")
        
        if transcribed_text == "[UNRECOGNIZED]":
            return

        if not transcribed_text:
            return
            
        # Get reference Ayah target text
        ayah_entry = full_surah_ayahs[target_ayah_idx]
        cur_ayah_num = ayah_entry.get("ayah_number")
        cur_text = ayah_entry.get("text", "")
        cur_words = [w for w in cur_text.split() if w]
        
        # 2. Match spoken words againstexpected Quranic words starting from the current target_word_idx
        alignments = align_spoken_to_expected(cur_words, transcribed_text, target_word_idx)
        
        if not alignments:
            return
            
        chunk_accuracy_sum = 0
        
        # 3. Stream real-time word assessments sequentially down to the client app
        for exp_idx, status in alignments:
            if not session_active:
                break
                
            word_acc = 1 if status == "correct" else (0.5 if status == "minor_mistake" else 0)
            chunk_accuracy_sum += word_acc
                
            payload = {
                "type": "word_assessment",
                "ayah_number": cur_ayah_num,
                "word_index": exp_idx,
                "status": status,
                "word_text": cur_words[exp_idx],
                "accuracy": word_acc
            }
            
            logger.info(f"Speech Assessment: Ayah {cur_ayah_num} word '{cur_words[exp_idx]}' (Index {exp_idx}) -> {status} (Acc: {word_acc}) (is_final={is_final})")
            await websocket.send_text(json.dumps(payload))
            
            # Update active recitation progression index ONLY if it's final
            if is_final:
                if exp_idx >= current_word_idx:
                    current_word_idx = exp_idx + 1
            
            # Subtle visual micro-animation delay on the client Mushaf screen
            await asyncio.sleep(0.05)
            
        # 4. Advance to the next Ayah dynamically if the active Ayah is fully recited
        if is_final and current_word_idx >= len(cur_words):
            logger.info(f"Ayah {cur_ayah_num} completely recited. Advancing surah flow.")
            next_ayah_idx = target_ayah_idx + 1
            if next_ayah_idx < len(full_surah_ayahs):
                current_ayah_idx = next_ayah_idx
                current_word_idx = 0
                next_ayah_num = full_surah_ayahs[next_ayah_idx].get("ayah_number")
                logger.info(f"Next Ayah set to: {next_ayah_num}")

    try:
        # 1. Listen for initial handshake metadata representing target Surah/Ayahs context
        handshake_data = await websocket.receive_text()
        logger.info(f"Received handshake: {handshake_data}")
        
        handshake = json.loads(handshake_data)
        if handshake.get("action") == "start_session":
            surah_num = handshake.get("surah")
            ayah_num = handshake.get("ayah")
            ayah_text = handshake.get("ayah_text", "")
            full_surah_ayahs = handshake.get("full_surah_ayahs", [])
            logger.info(f"Real-time session started for Surah {surah_num}, Ayah {ayah_num}. Multi-ayah count: {len(full_surah_ayahs)}")
            
            # Map starting ayah in the full list
            current_ayah_idx = 0
            if full_surah_ayahs:
                for idx, entry in enumerate(full_surah_ayahs):
                    if entry.get("ayah_number") == ayah_num:
                        current_ayah_idx = idx
                        break
            current_word_idx = 0
        else:
            logger.warning("Invalid handshake action. Closing connection.")
            await websocket.close(code=1008)
            return

        # 2. Main loop: Receive raw binary audio frames from the client in real-time
        while True:
            message = await websocket.receive()
            
            if "bytes" in message:
                chunk = message["bytes"]
                
                # Calculate real-time micro-energy of 16-bit PCM audio frame
                rms = calculate_rms(chunk)
                
                # 1. Calibration Phase: Capture initial ambient noise floor
                if not calibrated:
                    calibration_frames.append(rms)
                    is_speaking = False
                    
                    if len(calibration_frames) >= calibration_limit:
                        mean_rms = sum(calibration_frames) / len(calibration_frames)
                        max_rms = max(calibration_frames)
                        
                        noise_floor = mean_rms
                        speech_threshold = noise_floor + max(noise_floor * 0.80, 500.0)
                        
                        calibrated = True
                        logger.info(f"[VAD Calibration] Complete. Frames: {len(calibration_frames)}, "
                                    f"Mean RMS (Noise Floor): {noise_floor:.1f}, "
                                    f"Max Startup Spike: {max_rms:.1f}, "
                                    f"Speech Threshold: {speech_threshold:.1f}")
                    continue
                
                # 2. Dynamic Noise Floor Asymmetric Tracking
                if rms < noise_floor:
                    # Drop fast if environment gets quieter
                    noise_floor = 0.92 * noise_floor + 0.08 * rms
                else:
                    # Creep up extremely slowly to avoid desensitization
                    noise_floor = 0.999 * noise_floor + 0.001 * rms
                    
                speech_threshold = noise_floor + max(noise_floor * 0.80, 500.0)
                
                # 3. Voice Activity Detection Gate
                if rms > speech_threshold:
                    silence_count = 0
                    if not is_speaking:
                        is_speaking = True
                        last_partial_buffer_len = 0
                        logger.info(f"Voice Detected! (RMS: {rms:.1f}, Threshold: {speech_threshold:.1f}). Streaming voice segment...")
                        
                        # Notify client of voice onset for real-time UI response (blue glow)
                        if full_surah_ayahs and current_ayah_idx < len(full_surah_ayahs):
                            onset_payload = {
                                "type": "voice_onset",
                                "ayah_number": full_surah_ayahs[current_ayah_idx].get("ayah_number"),
                                "word_index": current_word_idx
                            }
                            await websocket.send_text(json.dumps(onset_payload))
                            
                    audio_buffer.extend(chunk)
                    
                    # Partial chunk processing to get real-time feedback as they speak
                    if len(audio_buffer) - last_partial_buffer_len >= 32000:
                        last_partial_buffer_len = len(audio_buffer)
                        pcm_copy = bytes(audio_buffer)
                        asyncio.create_task(process_speech_segment(pcm_copy, current_ayah_idx, current_word_idx, is_final=False))
                        
                else:
                    if is_speaking:
                        # Append the trailing silent chunk to ensure speech tail is preserved
                        audio_buffer.extend(chunk)
                        silence_count += 1
                        
                        # 5 silent frames (~320ms) indicates a pause for breath
                        if silence_count >= 5:
                            is_speaking = False
                            logger.info(f"Silence/Pause. (RMS: {rms:.1f}, Threshold: {speech_threshold:.1f}). Segment closed.")
                            
                            # Slice out the accumulated PCM data and clear the buffer for next segment
                            pcm_data = bytes(audio_buffer)
                            audio_buffer.clear()
                            
                            # Spawn an asynchronous non-blocking speech processing task
                            asyncio.create_task(process_speech_segment(pcm_data, current_ayah_idx, current_word_idx, is_final=True))
            elif "text" in message:
                pass
                
    except WebSocketDisconnect:
        logger.info("WebSocket disconnected gracefully by the client.")
    except Exception as e:
        logger.error(f"WebSocket error: {e}")
    finally:
        session_active = False
        try:
            await websocket.close()
        except Exception:
            pass
        logger.info("WebSocket connection cleaned up and closed.")
