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
    # Strip Tashkeel (Fathah, Dammah, Kasrah, Shaddah, Sukun, etc. but keep Superscript Alef \u0670)
    tashkeel_pattern = re.compile(r"[\u064B-\u0652\u0653\u0654\u0655]")
    text = re.sub(tashkeel_pattern, "", text)
    
    text = re.sub(r"[إأآٱ\u0670]", "ا", text) # Normalize Alifs and Superscript Alef
    text = re.sub(r"[ىی]", "ي", text)       # Normalize Alif Maqsurah and Farsi Yeh to Ya
    text = re.sub(r"ة", "ه", text)       # Normalize Ta Marbutah to Ha
    text = re.sub(r"ؤ", "و", text)       # Normalize Waw with Hamza
    text = re.sub(r"ئ", "ي", text)       # Normalize Ya with Hamza
    text = re.sub(r"ء", "", text)        # Remove standalone Hamza
    text = re.sub(r"[\u0640\u200a\u200b\u200c\u200d\u2060]", "", text) # Remove Tatweel and formatting chars
    
    # Phonetic normalization to handle South Asian (Bengali) Tajweed accents recognized poorly by ASR
    text = re.sub(r"[صث]", "س", text)    # Sad and Tha to Seen
    text = re.sub(r"[ذظض]", "ز", text)    # Dhal, Zha, Dhad to Zay
    text = re.sub(r"ط", "ت", text)       # Ta to Ta
    text = re.sub(r"ق", "ك", text)       # Qaf to Kaf
    
    # Remove standard punctuation and symbols (retain standard word characters and spaces)
    text = re.sub(r"[^\w\s]", "", text)
    text = text.strip()
    
    return text


def strip_arabic_prefixes(word: str) -> str:
    prefixes = ["وال", "فال", "بال", "كال", "ال", "لل", "وب", "وك", "ول", "فب", "فك", "فل"]
    for prefix in prefixes:
        if word.startswith(prefix) and len(word) > len(prefix) + 2:
            return word[len(prefix):]
    return word

def get_consonant_skeleton(word: str) -> str:
    vowels = set(['ا', 'ى', 'ئ', 'ؤ', 'ء', 'آ', 'أ', 'إ', 'ٰ'])
    mapping = {'ص': 'س', 'ث': 'س', 'ذ': 'ز', 'ظ': 'ز', 'ض': 'ز', 'ط': 'ت', 'ق': 'ك'}
    skeleton = ""
    for char in word:
        if char not in vowels:
            skeleton += mapping.get(char, char)
    return skeleton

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
        
    muq = {
        "يس": "ياسين",
        "الم": "الفلامميم",
        "طسم": "طاسينميم",
        "كهيعص": "كافهاياعينصاد",
        "حم": "حاميم",
        "ص": "صاد",
        "ق": "قاف",
        "ن": "نون"
    }
        
    w1_clean_ns = w1_clean.replace(" ", "")
    w2_clean_ns = w2_clean.replace(" ", "")
    
    # Apply muqatta'at normalization
    for k, v in muq.items():
        if w1_clean_ns == k: w1_clean_ns = v
        if w2_clean_ns == k: w2_clean_ns = v
    
    if w1_clean_ns == w2_clean_ns:
        return True
        
    # Handle merged words (Google ASR often merges words like صراطالذين, or short words like فيالارض)
    if w1_clean_ns in w2_clean_ns:
        if len(w1_clean_ns) >= 3 or w2_clean_ns.startswith(w1_clean_ns) or w2_clean_ns.endswith(w1_clean_ns):
            return True
    if w2_clean_ns in w1_clean_ns:
        if len(w1_clean_ns) - len(w2_clean_ns) <= 2:
            if len(w2_clean_ns) >= 3 or w1_clean_ns.startswith(w2_clean_ns) or w1_clean_ns.endswith(w2_clean_ns):
                return True

    w1_root = strip_arabic_prefixes(w1_clean_ns)
    w2_root = strip_arabic_prefixes(w2_clean_ns)
            
    # Calculate consonant skeleton
    sk1 = get_consonant_skeleton(w1_root)
    sk2 = get_consonant_skeleton(w2_root)
            
    dist = get_levenshtein_distance(sk1, sk2)
    
    # Require exact match for very short words, allow 1 typo for longer words
    if len(sk1) <= 2 and len(sk2) <= 2:
        return dist == 0
    elif len(sk1) <= 4 and len(sk2) <= 4:
        return dist <= 1
    else:
        return dist <= 2

def align_spoken_to_expected(expected_words: list, spoken_text: str, starting_index: int = 0) -> tuple[list, int]:
    """
    Aligns a transcription of spoken words with the expected Quranic words of an Ayah.
    Returns a tuple: (list of results, number of consumed spoken words)
    """
    spoken_words = [w for w in spoken_text.split() if w]
    if not spoken_words:
        return [], 0
    
    results = []
    i = starting_index
    j = 0
    
    while i < len(expected_words) and j < len(spoken_words):
        w_exp = expected_words[i]
        matched = False
        
        # 1. Lookahead up to 15 words
        lookahead_limit = min(15, len(spoken_words) - j)
        for lookahead in range(lookahead_limit):
            w_spk = spoken_words[j + lookahead]
            if is_similar(w_exp, w_spk):
                results.append((i, "correct"))
                j += lookahead + 1
                i += 1
                matched = True
                break
                
            # 2. Check combined spoken words (ASR splitting)
            combined_match = False
            combined_word = w_spk
            for combine_idx in range(1, 4):
                if j + lookahead + combine_idx < len(spoken_words):
                    combined_word += spoken_words[j + lookahead + combine_idx]
                    if is_similar(w_exp, combined_word):
                        results.append((i, "correct"))
                        j += lookahead + combine_idx + 1
                        i += 1
                        combined_match = True
                        matched = True
                        break
            if combined_match:
                break
                
        if matched:
            continue
            
        # 3. Check combined expected words (ASR merging)
        for exp_combine_count in range(1, 4):
            if i + exp_combine_count < len(expected_words):
                combined_exp = w_exp
                for c in range(1, exp_combine_count + 1):
                    combined_exp += expected_words[i + c]
                
                for lookahead in range(lookahead_limit):
                    w_spk = spoken_words[j + lookahead]
                    if is_similar(combined_exp, w_spk):
                        results.append((i, "correct"))
                        for _ in range(exp_combine_count):
                            results.append((i + _ + 1, "correct"))
                        j += lookahead + 1
                        i += exp_combine_count + 1
                        matched = True
                        break
            if matched:
                break
                
        if matched:
            continue
            
        # 4. Check if user skipped current expected word
        w_spk = spoken_words[j]
        future_match = False
        for future_i in range(i + 1, min(i + 8, len(expected_words))):
            if is_similar(expected_words[future_i], w_spk):
                future_match = True
                break
                
        if future_match:
            results.append((i, "major_mistake"))
            i += 1
            continue
            
        # 5. Evaluate mistake severity on current word
        sk_exp = get_consonant_skeleton(strip_arabic_prefixes(normalize_arabic_text(w_exp).replace(" ", "")))
        sk_spk = get_consonant_skeleton(strip_arabic_prefixes(normalize_arabic_text(w_spk).replace(" ", "")))
        
        dist = get_levenshtein_distance(sk_exp, sk_spk)
        
        if dist == 1 and abs(len(sk_exp) - len(sk_spk)) == 1 and len(sk_exp) >= 3:
            minor_limit = 1
        else:
            minor_limit = 0
            
        if dist <= minor_limit:
            results.append((i, "minor_mistake"))
            j += 1
            i += 1
        else:
            results.append((i, "major_mistake"))
            j += 1
            i += 1
            
    return results, j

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
    logger.info("==============================================")
    logger.info("=== NEW CODE LOADED: TATWEEL & SPACE FIXED ===")
    logger.info("==============================================")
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
    word_status_memory = {} # Prevents downgrading correct words during partial processing
    burst_task_sequence = {} # Scoped sequence numbers to prevent aborting final chunks
    global_completed_burst_id = 0 # Enforces chronological processing of bursts
    
    processing_lock = asyncio.Lock()
    current_burst_id = 0
    burst_start_state = {}
    
    # Audio buffer to accumulate vocal speech chunks for ASR segmenting
    audio_buffer = bytearray()
    silence_count = 0
    last_partial_buffer_len = 0
    bytes_to_remove_from_buffer = 0

    async def process_speech_segment(pcm_data: bytes, is_final: bool = True, seq_num: int = 0, burst_id: int = 0):
        nonlocal current_ayah_idx, current_word_idx, full_surah_ayahs, websocket, session_active, burst_start_state, burst_task_sequence, global_completed_burst_id
        
        try:
            if not session_active or not full_surah_ayahs:
                return
                
            if seq_num < burst_task_sequence.get(burst_id, 0):
                logger.info(f"Aborting stale speech segment before ASR (seq={seq_num} < {burst_task_sequence.get(burst_id, 0)})")
                return
                
            logger.info(f"Processing speech segment: {len(pcm_data)} bytes... (is_final={is_final}, seq={seq_num}, burst={burst_id})")
            
            # Call Google Web Speech API inside a thread pool
            transcribed_text = await asyncio.to_thread(transcribe_pcm_chunk, pcm_data)
            
            logger.info(f"ASR transcription output (is_final={is_final}): '{transcribed_text}'")
            
            # Guarantee strict chronological ordering across bursts to avoid capturing obsolete state
            while global_completed_burst_id < burst_id - 1:
                if not session_active:
                    return
                await asyncio.sleep(0.05)
            
            if transcribed_text == "[UNRECOGNIZED]" or not transcribed_text:
                return

            async with processing_lock:
                if seq_num < burst_task_sequence.get(burst_id, 0):
                    logger.info(f"Aborting stale speech segment after ASR (seq={seq_num} < {burst_task_sequence.get(burst_id, 0)})")
                    return

                if current_ayah_idx >= len(full_surah_ayahs):
                    return
                    
                if burst_id not in burst_start_state:
                    burst_start_state[burst_id] = (current_ayah_idx, current_word_idx)
                    
                target_ayah_idx, target_word_idx = burst_start_state[burst_id]
                
                if target_ayah_idx >= len(full_surah_ayahs):
                    return
                    
                local_ayah_idx = target_ayah_idx
                local_word_idx = target_word_idx
                
                spoken_words_list = [w for w in transcribed_text.split() if w]
                remaining_spoken_words = spoken_words_list.copy()
                
                # Cross-Ayah processing loop
                while remaining_spoken_words and local_ayah_idx < len(full_surah_ayahs):
                    if not session_active:
                        break
                        
                    cur_ayah_data = full_surah_ayahs[local_ayah_idx]
                    cur_words = [w for w in cur_ayah_data.get("text", "").split() if w]
                    
                    if local_word_idx >= len(cur_words):
                        next_ayah_idx = local_ayah_idx + 1
                        if next_ayah_idx < len(full_surah_ayahs):
                            local_ayah_idx = next_ayah_idx
                            local_word_idx = 0
                            cur_ayah_data = full_surah_ayahs[local_ayah_idx]
                            cur_words = [w for w in cur_ayah_data.get("text", "").split() if w]
                        else:
                            break
                    
                    # Process current ayah fragment
                    alignments, consumed_j = align_spoken_to_expected(cur_words, " ".join(remaining_spoken_words), local_word_idx)
                    
                    if not alignments and consumed_j == 0:
                        # No progress made, stop to avoid infinite loop
                        break
                        
                    for exp_idx, status in alignments:
                        if not session_active:
                            break
                            
                        # Skip sending premature major_mistake for partial chunks
                        if not is_final and status == "major_mistake":
                            if exp_idx >= local_word_idx:
                                local_word_idx = exp_idx + 1
                            continue
                            
                        mem_key = f"{local_ayah_idx}_{exp_idx}"
                        prev_acc = word_status_memory.get(mem_key, -1)
                        
                        word_acc = 100 if status == "correct" else (80 if status == "minor_mistake" else 0)
                        
                        if word_acc < prev_acc:
                            if prev_acc == 100:
                                status = "correct"
                                word_acc = 100
                            elif prev_acc == 80:
                                status = "minor_mistake"
                                word_acc = 80
                                
                        word_status_memory[mem_key] = word_acc
                        
                        payload = {
                            "type": "word_assessment",
                            "ayah_number": cur_ayah_data.get("ayah_number"),
                            "word_index": exp_idx,
                            "status": status,
                            "word_text": cur_words[exp_idx],
                            "accuracy": word_acc
                        }
                        await websocket.send_text(json.dumps(payload))
                            
                        if exp_idx >= local_word_idx:
                            local_word_idx = exp_idx + 1
                    
                    remaining_spoken_words = remaining_spoken_words[consumed_j:]
                    
                    if not remaining_spoken_words:
                        break
                        
                # Update global state ONLY with the furthest progression on the final segment.
                if is_final:
                    current_ayah_idx = local_ayah_idx
                    current_word_idx = local_word_idx

        except Exception as e:
            logger.error(f"Exception in process_speech_segment: {e}", exc_info=True)
        finally:
            if is_final and burst_id > global_completed_burst_id:
                global_completed_burst_id = burst_id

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
                
                # 2. Safely trim buffer if Ayah completed in background task
                if bytes_to_remove_from_buffer > 0:
                    if len(audio_buffer) > bytes_to_remove_from_buffer:
                        audio_buffer = bytearray(audio_buffer[bytes_to_remove_from_buffer:])
                    else:
                        audio_buffer.clear()
                    last_partial_buffer_len = 0
                    bytes_to_remove_from_buffer = 0
                    logger.info("Trimmed audio buffer to clear previous Ayah context.")
                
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
                        current_burst_id += 1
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
                    if len(audio_buffer) - last_partial_buffer_len >= 48000:
                        last_partial_buffer_len = len(audio_buffer)
                        pcm_copy = bytes(audio_buffer)
                        burst_task_sequence[current_burst_id] = burst_task_sequence.get(current_burst_id, 0) + 1
                        seq = burst_task_sequence[current_burst_id]
                        asyncio.create_task(process_speech_segment(pcm_copy, is_final=False, seq_num=seq, burst_id=current_burst_id))
                        
                    # Virtual Pause: Memory Limit to prevent system crash and "stuck" state
                    # 6 seconds * 32000 bytes/sec = 192000 bytes
                    if len(audio_buffer) >= 32000 * 15:
                        is_speaking = False
                        logger.info("Virtual Pause: 15-second limit reached. Forcing segment close to commit progress and clear memory.")
                        
                        pcm_data = bytes(audio_buffer)
                        audio_buffer.clear()
                        last_partial_buffer_len = 0
                        
                        burst_task_sequence[current_burst_id] = burst_task_sequence.get(current_burst_id, 0) + 1
                        seq = burst_task_sequence[current_burst_id]
                        asyncio.create_task(process_speech_segment(pcm_data, is_final=True, seq_num=seq, burst_id=current_burst_id))
                        
                else:
                    if is_speaking:
                        # Append the trailing silent chunk to ensure speech tail is preserved
                        audio_buffer.extend(chunk)
                        silence_count += 1
                        
                        # 7 silent frames (~450ms) indicates a pause for breath.
                        # Drops buffer context frequently to stop ASR from hallucinating future ayahs.
                        if silence_count >= 10:
                            is_speaking = False
                            logger.info(f"Silence/Pause. (RMS: {rms:.1f}, Threshold: {speech_threshold:.1f}). Segment closed.")
                            
                            # Slice out the accumulated PCM data and clear the buffer for next segment
                            pcm_data = bytes(audio_buffer)
                            audio_buffer.clear()
                            last_partial_buffer_len = 0
                            
                            # Spawn an asynchronous non-blocking speech processing task
                            burst_task_sequence[current_burst_id] = burst_task_sequence.get(current_burst_id, 0) + 1
                            seq = burst_task_sequence[current_burst_id]
                            asyncio.create_task(process_speech_segment(pcm_data, is_final=True, seq_num=seq, burst_id=current_burst_id))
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
