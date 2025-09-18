
#!/usr/bin/env python3
"""
Ecoverse - Word Document to Audiobook Converter
Leveraging Hugging Face models for high-quality audiobook generation from Word documents
"""

import os
import re
import json
import logging
import argparse
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import warnings
warnings.filterwarnings("ignore")

from gtts import gTTS

# Core libraries
import numpy as np
import soundfile as sf
# c:\Users\tatva\ecoverse_app.py
# ... existing code


# Word document processing
from docx import Document
import mammoth
from docx.shared import Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH

# Hugging Face libraries
from transformers import (
    AutoTokenizer, 
    AutoModel, 
    pipeline,
    logging as hf_logging
)
from datasets import Audio
import torch

# Text processing
import nltk
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.corpus import stopwords
import spacy
from textstat import flesch_reading_ease
import language_tool_python

# Additional audiobook libraries
import mutagen
from mutagen.id3 import ID3, TIT2, TPE1, TALB, TDRC, TCON, COMM

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('ecoverse.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Suppress HF warnings
hf_logging.set_verbosity_error()


class EcoverseConfig:
    """Configuration class for Ecoverse application"""

    def __init__(self):
        
        self.base_model = os.getenv("IBM_GRANITE_BASE_MODEL", "ibm-granite/granite-3.3-2b-base")
        self.base_token = os.getenv("IBM_GRANITE_BASE_TOKEN", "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")

        self.tts_model = os.getenv("IBM_GRANITE_TTS_MODEL", "ibm-granite/granite-speech-3.3-8b")
        self.tts_token = os.getenv("IBM_GRANITE_TTS_TOKEN", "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")

        self.supported_formats = ['wav', 'mp3', 'flac']
        self.default_sample_rate = 22050
        self.chunk_size = 1000  # Characters per chunk
        self.max_text_length = 50000  # Maximum text length

        self.tts_engine = "huggingface"  # Default TTS engine: 'huggingface' or 'gtts'

        # Audio quality settings
        self.audio_quality = {
            'sample_rate': 22050,
            'bit_depth': 16,
            'channels': 1,
        }


class TextPreprocessor:
    """Advanced text preprocessing for optimal TTS conversion"""
    
    def __init__(self):
        self.grammar_tool = None
        self.nlp = None
        try:
            # Load spaCy model for advanced NLP
            self.nlp = spacy.load("en_core_web_sm")
        except OSError:
            logger.warning("spaCy model not found. Install with: python -m spacy download en_core_web_sm")
        
        try:
            # Initialize grammar checker
            self.grammar_tool = language_tool_python.LanguageTool('en-US')
        except Exception as e:
            logger.warning(f"Grammar tool initialization failed: {e}")
    
    def normalize_text(self, text: str) -> str:
        """Normalize text for better TTS processing"""
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Fix common abbreviations
        abbreviations = {
            r'\bDr\.': 'Doctor',
            r'\bMr\.': 'Mister',
            r'\bMrs\.': 'Missus',
            r'\bMs\.': 'Miss',
            r'\betc\.': 'etcetera',
            r'\bi\.e\.': 'that is',
            r'\be\.g\.': 'for example',
            r'\bvs\.': 'versus',
        }
        
        for pattern, replacement in abbreviations.items():
            text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
        
        # Handle numbers
        text = self._convert_numbers(text)
        
        # Fix punctuation spacing
        text = re.sub(r'([.!?])\s*', r'\1 ', text)
        text = re.sub(r'\s+([.!?])', r'\1', text)
        
        return text.strip()
    
    def _convert_numbers(self, text: str) -> str:
        """Convert numbers to words for better pronunciation"""
        # Simple number conversion (can be expanded)
        number_words = {
            '0': 'zero', '1': 'one', '2': 'two', '3': 'three', '4': 'four',
            '5': 'five', '6': 'six', '7': 'seven', '8': 'eight', '9': 'nine',
            '10': 'ten', '11': 'eleven', '12': 'twelve', '13': 'thirteen',
            '14': 'fourteen', '15': 'fifteen', '16': 'sixteen', '17': 'seventeen',
            '18': 'eighteen', '19': 'nineteen', '20': 'twenty'
        }
        
        for num, word in number_words.items():
            text = re.sub(rf'\b{num}\b', word, text)
        
        return text
    
    def check_grammar(self, text: str) -> str:
        """Check and correct grammar issues"""
        if not self.grammar_tool:
            return text
        
        try:
            matches = self.grammar_tool.check(text)
            corrected = language_tool_python.utils.correct(text, matches)
            return corrected
        except Exception as e:
            logger.warning(f"Grammar check failed: {e}")
            return text
    
    def analyze_text_structure(self, text: str) -> Dict:
        """Analyze text structure for better audio generation"""
        sentences = sent_tokenize(text)
        words = word_tokenize(text)
        
        # Calculate reading metrics
        reading_ease = flesch_reading_ease(text)
        
        # Determine tone suggestions
        tone = self._determine_tone(text)
        
        analysis = {
            'sentence_count': len(sentences),
            'word_count': len(words),
            'character_count': len(text),
            'average_sentence_length': len(words) / len(sentences) if sentences else 0,
            'reading_ease_score': reading_ease,
            'suggested_tone': tone,
            'paragraphs': len(text.split('\n\n')),
        }
        
        return analysis
    
    def _determine_tone(self, text: str) -> str:
        """Determine appropriate tone based on text content"""
        text_lower = text.lower()
        
        # Keywords for different tones
        formal_keywords = ['therefore', 'furthermore', 'moreover', 'consequently']
        casual_keywords = ['hey', 'yeah', 'cool', 'awesome', 'gonna']
        educational_keywords = ['learn', 'understand', 'explain', 'definition']
        narrative_keywords = ['once', 'story', 'character', 'plot']
        
        scores = {
            'formal': sum(1 for word in formal_keywords if word in text_lower),
            'casual': sum(1 for word in casual_keywords if word in text_lower),
            'educational': sum(1 for word in educational_keywords if word in text_lower),
            'narrative': sum(1 for word in narrative_keywords if word in text_lower)
        }
        
        return max(scores.items(), key=lambda x: x[1])[0]
    
    def chunk_text(self, text: str, chunk_size: int = 1000) -> List[str]:
        """Split text into manageable chunks for processing"""
        sentences = sent_tokenize(text)
        chunks = []
        current_chunk = ""
        
        for sentence in sentences:
            if len(current_chunk) + len(sentence) <= chunk_size:
                current_chunk += sentence + " "
            else:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                current_chunk = sentence + " "
        
        if current_chunk:
            chunks.append(current_chunk.strip())
        
        return chunks


class AudioProcessor:
    """Advanced audio processing and enhancement"""
    
    def __init__(self, config: EcoverseConfig):
        self.config = config
        self.sample_rate = config.audio_quality['sample_rate']
    
    def enhance_audio(self, audio_data: np.ndarray) -> np.ndarray:
        """Apply audio enhancements"""
        # Normalize audio
        audio_data = librosa.util.normalize(audio_data)
        
        # Remove silence
        audio_data = self._remove_silence(audio_data)
        
        # Apply noise reduction (basic implementation)
        audio_data = self._reduce_noise(audio_data)
        
        return audio_data
    
    def _remove_silence(self, audio_data: np.ndarray, 
                       threshold: float = 0.01) -> np.ndarray:
        """Remove silence from audio"""
        return librosa.effects.trim(audio_data, top_db=20)[0]
    
    def _reduce_noise(self, audio_data: np.ndarray) -> np.ndarray:
        """Basic noise reduction using spectral subtraction"""
        # Simple spectral subtraction
        stft = librosa.stft(audio_data)
        magnitude = np.abs(stft)
        phase = np.angle(stft)
        
        # Estimate noise from first 0.5 seconds
        noise_frames = int(0.5 * self.sample_rate / 512)
        noise_profile = np.mean(magnitude[:, :noise_frames], axis=1, keepdims=True)
        
        # Subtract noise
        clean_magnitude = magnitude - 0.5 * noise_profile
        clean_magnitude = np.maximum(clean_magnitude, 0.1 * magnitude)
        
        clean_stft = clean_magnitude * np.exp(1j * phase)
        clean_audio = librosa.istft(clean_stft)
        
        return clean_audio
    
    def convert_format(self, audio_path: str, output_format: str) -> str:
        """Convert audio to specified format"""
        try:
            audio = AudioSegment.from_file(audio_path)
            
            # Apply dynamic range compression
            audio = compress_dynamic_range(audio)
            
            # Normalize
            audio = normalize(audio)
            
            output_path = audio_path.replace('.wav', f'.{output_format}')
            
            if output_format == 'mp3':
                audio.export(output_path, format='mp3', bitrate=self.config.audio_quality['bitrate'])
            elif output_format == 'flac':
                audio.export(output_path, format='flac')
            else:
                audio.export(output_path, format=output_format)
            
            return output_path
        except Exception as e:
            logger.error(f"Audio format conversion failed: {e}")
            return audio_path


class WordDocumentProcessor:
    """Advanced Word document processor for audiobook conversion"""
    
    def __init__(self):
        self.supported_extensions = ['.docx', '.doc']
        
    def extract_text_from_docx(self, file_path: str) -> Dict:
        """Extract structured text from DOCX file"""
        try:
            doc = Document(file_path)
            
            # Extract document properties
            core_properties = doc.core_properties
            title = core_properties.title or "Untitled"
            author = core_properties.author or "Unknown Author"
            subject = core_properties.subject or ""
            
            # Extract text with structure preservation
            chapters = []
            current_chapter = {"title": "", "content": ""}
            chapter_count = 0
            
            for para in doc.paragraphs:
                text = para.text.strip()
                if not text:
                    continue
                
                # Detect chapter headings (typically bold, larger font, or heading styles)
                is_heading = (
                    para.style.name.startswith('Heading') or
                    any(run.bold for run in para.runs if run.text.strip()) and len(text) < 100
                )
                
                if is_heading and any(keyword in text.lower() for keyword in ['chapter', 'part', 'section']):
                    # Save previous chapter
                    if current_chapter["content"]:
                        chapters.append(current_chapter)
                    
                    # Start new chapter
                    chapter_count += 1
                    current_chapter = {
                        "title": text,
                        "content": "",
                        "number": chapter_count
                    }
                else:
                    current_chapter["content"] += text + "\n\n"
            
            # Add final chapter
            if current_chapter["content"]:
                chapters.append(current_chapter)
            
            # If no chapters detected, treat whole document as one chapter
            if not chapters:
                full_text = "\n\n".join([para.text for para in doc.paragraphs if para.text.strip()])
                chapters = [{
                    "title": title or "Complete Book",
                    "content": full_text,
                    "number": 1
                }]
            
            return {
                "success": True,
                "title": title,
                "author": author,
                "subject": subject,
                "chapters": chapters,
                "total_chapters": len(chapters),
                "word_count": sum(len(chapter["content"].split()) for chapter in chapters)
            }
            
        except Exception as e:
            logger.error(f"DOCX extraction failed: {e}")
            return {"success": False, "error": str(e)}
    
    def extract_text_from_doc(self, file_path: str) -> Dict:
        """Extract text from older DOC files using mammoth"""
        try:
            with open(file_path, "rb") as docx_file:
                result = mammoth.extract_raw_text(docx_file)
                text = result.value
                
                # Basic chapter detection for plain text
                chapters = self._detect_chapters_in_plain_text(text)
                
                # Extract basic metadata from filename
                filename = Path(file_path).stem
                
                return {
                    "success": True,
                    "title": filename,
                    "author": "Unknown Author",
                    "subject": "",
                    "chapters": chapters,
                    "total_chapters": len(chapters),
                    "word_count": len(text.split())
                }
                
        except Exception as e:
            logger.error(f"DOC extraction failed: {e}")
            return {"success": False, "error": str(e)}
    
    def _detect_chapters_in_plain_text(self, text: str) -> List[Dict]:
        """Detect chapters in plain text based on common patterns"""
        # This is a simplistic implementation. Can be improved with more advanced NLP.
        chapter_pattern = re.compile(r'^(CHAPTER|PART|SECTION)\s+\d+', re.IGNORECASE | re.MULTILINE)
        
        parts = chapter_pattern.split(text)
        
        if len(parts) <= 1:
            return [{"title": "Full Text", "content": text, "number": 1}]
        
        chapters = []
        # The first part is content before the first chapter marker
        if parts[0].strip():
            chapters.append({"title": "Prologue", "content": parts[0].strip(), "number": 0})
        
        # Process detected chapters
        chapter_content = parts[1:]
        for i in range(0, len(chapter_content), 2):
            title = chapter_content[i].strip()
            content = chapter_content[i+1].strip() if (i+1) < len(chapter_content) else ""
            chapters.append({
                "title": title,
                "content": content,
                "number": len(chapters) + 1
            })
            
        return chapters

    def process_document(self, file_path: str) -> Dict:
        """Process a document based on its extension"""
        ext = Path(file_path).suffix.lower()
        
        if ext not in self.supported_extensions:
            return {"success": False, "error": f"Unsupported file format: {ext}"}
        
        if ext == '.docx':
            return self.extract_text_from_docx(file_path)
        elif ext == '.doc':
            return self.extract_text_from_doc(file_path)
        
        return {"success": False, "error": "Processing failed for unknown reasons."}


class AudiobookGenerator:
    """Generates audiobook structure and metadata"""
    
    def __init__(self, config: EcoverseConfig):
        self.config = config
    
    def create_audiobook_structure(self, chapters: List[Dict], doc_info: Dict) -> Dict:
        """Create the overall structure for the audiobook"""
        metadata = {
            "title": doc_info.get("title", "Untitled Audiobook"),
            "artist": doc_info.get("author", "Unknown Author"),
            "album": doc_info.get("title", "Untitled Audiobook"),
            "genre": "Audiobook",
            "date": datetime.now().strftime("%Y"),
            "comment": f"Generated by Ecoverse on {datetime.now().strftime('%Y-%m-%d')}"
        }
        
        return {
            "metadata": metadata,
            "chapters": [self.create_chapter_audio(ch, {}) for ch in chapters]
        }
    
    def create_chapter_audio(self, chapter_data: Dict, chapter_metadata: Dict) -> Dict:
        """Prepare a single chapter for audio generation"""
        return {
            "title": chapter_data.get("title", f"Chapter {chapter_data.get('number', 0)}"),
            "content": chapter_data.get("content", ""),
            "number": chapter_data.get("number", 0)
        }
    
    def add_audiobook_metadata(self, audio_path: str, metadata: Dict):
        """Add ID3 metadata to the final audiobook file"""
        try:
            audio = ID3(audio_path)
        except Exception:
            audio = ID3()

        audio['TIT2'] = TIT2(encoding=3, text=metadata.get('title', ''))
        audio['TPE1'] = TPE1(encoding=3, text=metadata.get('artist', ''))
        audio['TALB'] = TALB(encoding=3, text=metadata.get('album', ''))
        audio['TDRC'] = TDRC(encoding=3, text=metadata.get('date', ''))
        audio['TCON'] = TCON(encoding=3, text=metadata.get('genre', ''))
        audio['COMM'] = COMM(encoding=3, lang='eng', desc='Comment', text=metadata.get('comment', ''))
        
        try:
            audio.save(audio_path)
            logger.info(f"Metadata added to {audio_path}")
        except Exception as e:
            logger.error(f"Failed to save metadata: {e}")


class EcoverseApp:
    """Main Ecoverse application class for Word to Audiobook conversion"""
    
    def __init__(self):
        self.config = EcoverseConfig()
        self.preprocessor = TextPreprocessor()
        self.audio_processor = AudioProcessor(self.config)
        self.doc_processor = WordDocumentProcessor()
        self.audiobook_generator = AudiobookGenerator(self.config)
        self.tts_pipeline = None
        self.feedback_data = []
        
        # Initialize TTS pipeline
        self._initialize_tts()
    
    def process_word_document(self, doc_path: str, output_format: str = 'mp3') -> Dict:
        """Main pipeline: Word document to audiobook"""
        try:
            logger.info(f"Processing Word document: {doc_path}")
            
            # Extract text and metadata from Word document
            doc_result = self.doc_processor.process_document(doc_path)
            if not doc_result["success"]:
                return {"success": False, "error": doc_result["error"]}
            
            logger.info(f"Extracted {doc_result['total_chapters']} chapters, {doc_result['word_count']} words")
            
            # Create audiobook structure
            audiobook_data = self.audiobook_generator.create_audiobook_structure(
                doc_result["chapters"], 
                doc_result
            )
            
            # Process each chapter
            all_audio_files = []
            total_duration = 0
            
            for i, chapter in enumerate(doc_result["chapters"]):
                logger.info(f"Processing chapter {i+1}/{len(doc_result['chapters'])}: {chapter['title']}")
                
                # Preprocess chapter content
                processed_content = self.preprocessor.normalize_text(chapter["content"])
                corrected_content = self.preprocessor.check_grammar(processed_content)
                
                # Create chapter intro
                chapter_intro = f"Chapter {chapter['number']}: {chapter['title']}"
                full_chapter_content = chapter_intro + "\n\n" + corrected_content
                
                # Generate audio for chapter
                chapter_audio_files, chapter_duration = self._process_chapter_audio(
                    full_chapter_content, i
                )
                
                if chapter_audio_files:
                    all_audio_files.extend(chapter_audio_files)
                    total_duration += chapter_duration
                    
                    # Update audiobook data
                    audiobook_data["chapters"].append({
                        "number": chapter['number'],
                        "title": chapter['title'],
                        "duration": chapter_duration,
                        "word_count": len(chapter["content"].split())
                    })
            
            # Combine all chapters into final audiobook
            audiobook_file = self._create_final_audiobook(
                all_audio_files, 
                doc_result["title"], 
                output_format
            )
            
            # Add metadata to audiobook file
            self.audiobook_generator.add_audiobook_metadata(audiobook_file, {
                "title": doc_result["title"],
                "author": doc_result["author"],
                "narrator": "Ecoverse AI Narrator"
            })
            
            # Update final audiobook data
            audiobook_data["total_duration"] = total_duration
            audiobook_data["audiobook_file"] = audiobook_file
            audiobook_data["processing_completed"] = datetime.now().isoformat()
            
            # Clean up temporary files
            self._cleanup_temp_files(all_audio_files)
            
            # Save audiobook information
            info_file = f"{doc_result['title']}_audiobook_info.json"
            with open(info_file, 'w', encoding='utf-8') as f:
                json.dump(audiobook_data, f, indent=2, ensure_ascii=False)
            
            logger.info("Audiobook creation completed successfully")
            
            return {
                "success": True,
                "audiobook_file": audiobook_file,
                "audiobook_data": audiobook_data,
                "info_file": info_file,
                "total_duration_formatted": self._format_duration(total_duration)
            }
            
        except Exception as e:
            logger.error(f"Word document processing failed: {e}")
            return {"success": False, "error": str(e)}
    
    def _process_chapter_audio(self, chapter_content: str, chapter_index: int) -> Tuple[List[str], float]:
        """Process a single chapter into audio"""
        try:
            # Chunk the chapter content
            chunks = self.preprocessor.chunk_text(chapter_content, self.config.chunk_size)
            
            chapter_audio_files = []
            chapter_duration = 0
            
            for i, chunk in enumerate(chunks):
                chunk_file, chunk_duration = self._generate_audio_chunk(
                    chunk, 
                    f"{chapter_index}_{i}"
                )
                if chunk_file:
                    chapter_audio_files.append(chunk_file)
                    chapter_duration += chunk_duration
            
            return chapter_audio_files, chapter_duration
            
        except Exception as e:
            logger.error(f"Chapter audio processing failed: {e}")
            return [], 0.0
    
    def _create_final_audiobook(self, audio_files: List[str], title: str, 
                               output_format: str) -> str:
        """Create final audiobook file"""
        try:
            # Create intro announcement
            intro_text = f"Welcome to the audiobook: {title}. Generated by Ecoverse."
            intro_file, _ = self._generate_audio_chunk(intro_text, "intro")
            
            # Start with intro
            combined = AudioSegment.from_wav(intro_file) if intro_file else AudioSegment.empty()
            combined += AudioSegment.silent(duration=2000)  # 2 second pause
            
            # Add all chapters
            for audio_file in audio_files:
                try:
                    audio_segment = AudioSegment.from_wav(audio_file)
                    combined += audio_segment
                    combined += AudioSegment.silent(duration=1000)  # 1 second pause between chunks
                except Exception as e:
                    logger.warning(f"Failed to add audio file {audio_file}: {e}")
            
            # Generate safe filename
            safe_title = re.sub(r'[^\w\-_\. ]', '_', title)
            output_file = f"{safe_title}_audiobook.{output_format}"
            
            # Export with high quality settings
            if output_format.lower() == 'mp3':
                combined.export(
                    output_file, 
                    format="mp3",
                    bitrate="192k",
                    parameters=["-q:a", "0"]  # Highest quality
                )
            else:
                combined.export(output_file, format=output_format)
            
            # Clean up intro file
            if intro_file and os.path.exists(intro_file):
                os.remove(intro_file)
            
            logger.info(f"Final audiobook created: {output_file}")
            return output_file
            
        except Exception as e:
            logger.error(f"Final audiobook creation failed: {e}")
            return ""
    
    def _initialize_tts(self):
        """Initialize the TTS pipeline"""
        try:
            # Set up authentication
            os.environ['HUGGINGFACE_HUB_TOKEN'] = self.config.tts_token
            
            logger.info("Initializing TTS pipeline...")
            
            # Initialize TTS pipeline with Granite model
            self.tts_pipeline = pipeline(
                "text-to-speech",
                model=self.config.tts_model,
                tokenizer=self.config.tts_model,
                device=0 if torch.cuda.is_available() else -1,
                use_auth_token=self.config.tts_token
            )
            
            logger.info("TTS pipeline initialized successfully")
            
        except Exception as e:
            logger.error(f"TTS initialization failed: {e}")
            # Fallback to a working model
            try:
                self.tts_pipeline = pipeline(
                    "text-to-speech",
                    model="microsoft/speecht5_tts",
                    device=0 if torch.cuda.is_available() else -1
                )
                logger.info("Fallback TTS model initialized")
            except Exception as fallback_error:
                logger.error(f"Fallback TTS initialization failed: {fallback_error}")
                raise
    
    def process_text(self, text: str, title: str = "Untitled", 
                    author: str = "Unknown") -> Dict:
        """Main text processing pipeline"""
        try:
            logger.info(f"Processing text: '{title}' by {author}")
            
            # Validate input
            if len(text) > self.config.max_text_length:
                raise ValueError(f"Text too long. Maximum length: {self.config.max_text_length}")
            
            # Preprocess text
            normalized_text = self.preprocessor.normalize_text(text)
            corrected_text = self.preprocessor.check_grammar(normalized_text)
            
            # Analyze text structure
            analysis = self.preprocessor.analyze_text_structure(corrected_text)
            logger.info(f"Text analysis: {analysis}")
            
            # Chunk text for processing
            chunks = self.preprocessor.chunk_text(corrected_text, self.config.chunk_size)
            logger.info(f"Text split into {len(chunks)} chunks")
            
            # Generate audio
            audio_files = []
            total_duration = 0
            
            for i, chunk in enumerate(chunks):
                logger.info(f"Processing chunk {i+1}/{len(chunks)}")
                audio_file, duration = self._generate_audio_chunk(chunk, i)
                if audio_file:
                    audio_files.append(audio_file)
                    total_duration += duration
            
            # Combine audio files
            final_audio_path = self._combine_audio_files(audio_files, title)
            
            # Generate metadata
            metadata = self._generate_metadata(title, author, total_duration, analysis)
            
            # Clean up temporary files
            self._cleanup_temp_files(audio_files)
            
            result = {
                'success': True,
                'audio_file': final_audio_path,
                'metadata': metadata,
                'analysis': analysis,
                'processing_time': datetime.now().isoformat()
            }
            
            logger.info("Text processing completed successfully")
            return result
            
        except Exception as e:
            logger.error(f"Text processing failed: {e}")
            return {
                'success': False,
                'error': str(e),
                'processing_time': datetime.now().isoformat()
            }
    
    def _generate_audio_chunk(self, text: str, chunk_index: int) -> Tuple[Optional[str], float]:
        """Generate audio for a text chunk"""
        try:
            if not self.tts_pipeline:
                raise RuntimeError("TTS pipeline not initialized")
            
            # Generate speech
            result = self.tts_pipeline(text)
            
            # Extract audio data
            if isinstance(result, dict) and 'audio' in result:
                audio_data = result['audio']
                sample_rate = result.get('sampling_rate', self.config.default_sample_rate)
            else:
                audio_data = result
                sample_rate = self.config.default_sample_rate
            
            # Ensure audio_data is numpy array
            if not isinstance(audio_data, np.ndarray):
                audio_data = np.array(audio_data)
            
            # Enhance audio
            enhanced_audio = self.audio_processor.enhance_audio(audio_data)
            
            # Save chunk
            chunk_path = f"temp_chunk_{chunk_index}.wav"
            sf.write(chunk_path, enhanced_audio, sample_rate)
            
            # Calculate duration
            duration = len(enhanced_audio) / sample_rate
            
            return chunk_path, duration
            
        except Exception as e:
            logger.error(f"Audio generation failed for chunk {chunk_index}: {e}")
            return None, 0.0
    
    def _combine_audio_files(self, audio_files: List[str], title: str) -> str:
        """Combine multiple audio files into one"""
        try:
            combined = AudioSegment.empty()
            
            for audio_file in audio_files:
                audio_segment = AudioSegment.from_wav(audio_file)
                combined += audio_segment
                # Add small pause between chunks
                combined += AudioSegment.silent(duration=500)  # 0.5 second pause
            
            # Generate output filename
            safe_title = re.sub(r'[^\w\-_\. ]', '_', title)
            output_path = f"{safe_title}_audiobook.wav"
            
            # Export combined audio
            combined.export(output_path, format="wav")
            
            logger.info(f"Combined audio saved as: {output_path}")
            return output_path
            
        except Exception as e:
            logger.error(f"Audio combination failed: {e}")
            return ""
    
    def _generate_metadata(self, title: str, author: str, duration: float, 
                          analysis: Dict) -> Dict:
        """Generate comprehensive metadata"""
        return {
            'title': title,
            'author': author,
            'duration_seconds': duration,
            'duration_formatted': self._format_duration(duration),
            'creation_date': datetime.now().isoformat(),
            'word_count': analysis['word_count'],
            'sentence_count': analysis['sentence_count'],
            'reading_ease_score': analysis['reading_ease_score'],
            'suggested_tone': analysis['suggested_tone'],
            'format': 'WAV',
            'sample_rate': self.config.audio_quality['sample_rate'],
            'channels': self.config.audio_quality['channels'],
            'generated_by': 'Ecoverse v1.0'
        }
    
    def _format_duration(self, seconds: float) -> str:
        """Format duration in HH:MM:SS format"""
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        seconds = int(seconds % 60)
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"
    
    def _cleanup_temp_files(self, temp_files: List[str]):
        """Clean up temporary files"""
        for file_path in temp_files:
            try:
                if os.path.exists(file_path):
                    os.remove(file_path)
            except Exception as e:
                logger.warning(f"Failed to remove temp file {file_path}: {e}")
    
    def convert_audio_format(self, audio_path: str, output_format: str) -> str:
        """Convert audio to different format"""
        return self.audio_processor.convert_format(audio_path, output_format)
    
    def collect_feedback(self, audio_quality: int, user_experience: int, 
                        comments: str = ""):
        """Collect user feedback"""
        feedback = {
            'timestamp': datetime.now().isoformat(),
            'audio_quality': audio_quality,  # 1-5 scale
            'user_experience': user_experience,  # 1-5 scale
            'comments': comments
        }
        self.feedback_data.append(feedback)
        
        # Save feedback to file
        try:
            with open('feedback.json', 'w') as f:
                json.dump(self.feedback_data, f, indent=2)
            logger.info("Feedback saved successfully")
        except Exception as e:
            logger.error(f"Failed to save feedback: {e}")
    
    def get_feedback_summary(self) -> Dict:
        """Get summary of collected feedback"""
        if not self.feedback_data:
            return {'message': 'No feedback available'}
        
        audio_scores = [f['audio_quality'] for f in self.feedback_data]
        ux_scores = [f['user_experience'] for f in self.feedback_data]
        
        return {
            'total_feedback': len(self.feedback_data),
            'average_audio_quality': sum(audio_scores) / len(audio_scores),
            'average_user_experience': sum(ux_scores) / len(ux_scores),
            'latest_comments': [f['comments'] for f in self.feedback_data[-5:] if f['comments']]
        }


def main():
    """Main function with CLI interface for Word to Audiobook conversion"""
    parser = argparse.ArgumentParser(description='Ecoverse - Word Document to Audiobook Converter')
    parser.add_argument('--input', '-i', required=True, 
                       help='Input Word document path (.docx or .doc)')
    parser.add_argument('--format', '-f', choices=['mp3', 'wav', 'flac'], 
                       default='mp3', help='Output audiobook format')
    parser.add_argument('--quality', '-q', choices=['high', 'medium', 'low'], 
                       default='high', help='Audio quality setting')
    parser.add_argument('--tts-engine', choices=['huggingface', 'gtts'], default='huggingface',
                        help='Text-to-Speech engine to use')
    parser.add_argument('--feedback', action='store_true', 
                       help='Enable feedback collection after processing')
    parser.add_argument('--preview', action='store_true',
                       help='Show document preview before processing')
    
    args = parser.parse_args()
    
    # Validate input file
    if not os.path.exists(args.input):
        print(f"❌ Input file not found: {args.input} - ecoverse_app.py:940")
        return
    
    if not args.input.lower().endswith(('.docx', '.doc')):
        print(f"❌ Unsupported file format. Please use .docx or .doc files - ecoverse_app.py:944")
        return
    
    print("🚀 Ecoverse Audiobook Generator - ecoverse_app.py:947")
    print("= - ecoverse_app.py:948" * 50)
    
    # Initialize app
    app = EcoverseApp()
    app.config.tts_engine = args.tts_engine
    
    try:
        # Preview mode
        if args.preview:
            print("📖 Document Preview - ecoverse_app.py:957")
            doc_result = app.doc_processor.process_document(args.input)
            if doc_result["success"]:
                print(f"📚 Title: {doc_result['title']} - ecoverse_app.py:960")
                print(f"✍️  Author: {doc_result['author']} - ecoverse_app.py:961")
                print(f"📄 Total Chapters: {doc_result['total_chapters']} - ecoverse_app.py:962")
                print(f"📝 Word Count: {doc_result['word_count']:,} - ecoverse_app.py:963")
                print("\n📋 Chapters: - ecoverse_app.py:964")
                for i, chapter in enumerate(doc_result['chapters'][:5]):  # Show first 5 chapters
                    print(f"{i+1}. {chapter['title']} ({len(chapter['content'].split())} words) - ecoverse_app.py:966")
                if len(doc_result['chapters']) > 5:
                    print(f"... and { - ecoverse_app.py:968"len(doc_result['chapters'])  5} more chapters")
                
                proceed = input("\n🤔 Proceed with audiobook generation? (y/n): ").lower()
                if proceed != 'y':
                    print("👋 Goodbye! - ecoverse_app.py:972")
                    return
            else:
                print(f"❌ Preview failed: {doc_result['error']} - ecoverse_app.py:975")
                return
        
        # Process Word document to audiobook
        print(f"🔄 Processing Word document: {os.path.basename(args.input)} - ecoverse_app.py:979")
        print("⏳ This may take several minutes depending on document size... - ecoverse_app.py:980")
        
        result = app.process_word_document(args.input, args.format)
        
        if result['success']:
            print("\n - ecoverse_app.py:985" + "=" * 50)
            print("🎉 AUDIOBOOK GENERATION SUCCESSFUL! - ecoverse_app.py:986")
            print("= - ecoverse_app.py:987" * 50)
            
            # Display results
            audiobook_data = result['audiobook_data']
            metadata = audiobook_data['metadata']
            
            print(f"🎧 Audiobook: {result['audiobook_file']} - ecoverse_app.py:993")
            print(f"📚 Title: {metadata['title']} - ecoverse_app.py:994")
            print(f"✍️  Author: {metadata['author']} - ecoverse_app.py:995")
            print(f"🎙️  Narrator: {metadata['narrator']} - ecoverse_app.py:996")
            print(f"⏱️  Total Duration: {result['total_duration_formatted']} - ecoverse_app.py:997")
            print(f"📖 Total Chapters: {metadata['total_chapters']} - ecoverse_app.py:998")
            print(f"🔊 Audio Format: {metadata.get('format', args.format.upper())} - ecoverse_app.py:999")
            print(f"📊 Quality: {audiobook_data['file_info']['quality']} - ecoverse_app.py:1000")
            
            print(f"\n📋 Chapter Breakdown: - ecoverse_app.py:1002")
            for chapter in audiobook_data['chapters']:
                chapter_duration = app._format_duration(chapter['duration'])
                print(f"• Chapter {chapter['number']}: {chapter['title']}  {chapter_duration} - ecoverse_app.py:1005")
            
            print(f"\n📁 Files Created: - ecoverse_app.py:1007")
            print(f"🎧 Audiobook: {result['audiobook_file']} - ecoverse_app.py:1008")
            print(f"📄 Info File: {result['info_file']} - ecoverse_app.py:1009")
            
            # File size information
            try:
                file_size = os.path.getsize(result['audiobook_file']) / (1024 * 1024)  # MB
                print(f"💾 File Size: {file_size:.1f} MB - ecoverse_app.py:1014")
            except:
                pass
            
            # Feedback collection
            if args.feedback:
                print("\n - ecoverse_app.py:1020" + "=" * 50)
                print("📝 FEEDBACK COLLECTION - ecoverse_app.py:1021")
                print("= - ecoverse_app.py:1022" * 50)
                try:
                    print("Please rate your experience (15 scale): - ecoverse_app.py:1024")
                    audio_quality = int(input("🔊 Audio quality: "))
                    user_experience = int(input("👤 Overall experience: "))
                    speed = int(input("⚡ Processing speed: "))
                    comments = input("💭 Additional comments (optional): ")
                    
                    app.collect_feedback(audio_quality, user_experience, comments)
                    
                    # Extended feedback for audiobooks
                    extended_feedback = {
                        'audiobook_length': result['total_duration_formatted'],
                        'chapter_count': metadata['total_chapters'],
                        'file_format': args.format,
                        'processing_speed_rating': speed,
                        'timestamp': datetime.now().isoformat()
                    }
                    
                    print("✅ Thank you for your feedback! - ecoverse_app.py:1041")
                    print("📊 Your feedback helps improve Ecoverse! - ecoverse_app.py:1042")
                    
                except ValueError:
                    print("⚠️  Invalid input for feedback ratings - ecoverse_app.py:1045")
                except KeyboardInterrupt:
                    print("\n👋 Feedback skipped - ecoverse_app.py:1047")
            
            print(f"\n🎊 Audiobook '{metadata['title']}' is ready to enjoy! - ecoverse_app.py:1049")
            print("🎵 Happy listening! 🎵 - ecoverse_app.py:1050")
        
        else:
            print(f"\n❌ AUDIOBOOK GENERATION FAILED - ecoverse_app.py:1053")
            print(f"💥 Error: {result['error']} - ecoverse_app.py:1054")
            print("🔍 Check the log file (ecoverse.log) for detailed error information - ecoverse_app.py:1055")
    
    except KeyboardInterrupt:
        print(f"\n⏸️  Process interrupted by user - ecoverse_app.py:1058")
        print("🧹 Cleaning up temporary files... - ecoverse_app.py:1059")
    except FileNotFoundError:
        print(f"❌ Input file not found: {args.input} - ecoverse_app.py:1061")
    except PermissionError:
        print(f"❌ Permission denied accessing: {args.input} - ecoverse_app.py:1063")
    except Exception as e:
        print(f"❌ Unexpected error: {e} - ecoverse_app.py:1065")
        logger.error(f"Main execution failed: {e}")
        print("🔍 Check the log file (ecoverse.log) for detailed error information - ecoverse_app.py:1067")


if __name__ == "__main__":
    print("""
    ███████╗ ██████╗ ██████╗ ██╗   ██╗███████╗██████╗ ███████╗███████╗
    ██╔════╝██╔════╝██╔═══██╗██║   ██║██╔════╝██╔══██╗██╔════╝██╔════╝
    █████╗  ██║     ██║   ██║██║   ██║█████╗  ██████╔╝███████╗█████╗
    ██╔══╝  ██║     ██║   ██║╚██╗ ██╔╝██╔══╝  ██╔══██╗╚════██║██╔══╝
    ███████╗╚██████╗╚██████╔╝ ╚████╔╝ ███████╗██║  ██║███████║███████╗
    ╚══════╝ ╚═════╝ ╚═════╝   ╚═══╝  ╚══════╝╚═╝  ╚═╝╚══════╝╚══════╝

    🎧 Word Document to Audiobook Converter v2.0 🎧
    Powered by Hugging Face AI Models
    """)
    main()
