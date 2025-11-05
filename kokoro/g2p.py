from misaki import en, espeak
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)

@dataclass
class G2PItem:
    text: str
    language: str

@dataclass
class G2PResult:
    phonemes: str
    text: str
    lang: str
    lang_name: str

class G2PConverter:
    def __init__(self):
        self.g2p_processors = {}
        self._initialize_processors()
    
    def _initialize_processors(self):
        # Only american english for now
        self.lang_codes = {
            'a': 'American English'
        }
        try:
            us_en = espeak.EspeakFallback(british=False)
        except Exception as e:
            logger.warning(f"Failed to load g2p for american english: {e}")
            us_en = None
        
        self.g2p_processors['a'] = en.G2P(trf=False, british=False, fallback=us_en, unk='')
    
    def process_single_item(self, text: str, lang: str) -> G2PResult:
        lang_code = lang.lower()
        if lang_code not in self.g2p_processors:
            supported_langs = list(self.g2p_processors.keys())
            raise ValueError(f"Language provided not supported: {lang}. Supported: {supported_langs}")
        
        g2p_processor = self.g2p_processors[lang_code]
        
        if lang_code in ['a']:
            # when english, processor returns tuple in format (graphemes, tokens)
            _, tokens = g2p_processor(text)
            phonemes = ''.join((t.phonemes or '') + (' ' if t.whitespace else '') for t in tokens).strip()
        else:
            phonemes, _ = g2p_processor(text)

        return G2PResult(
            phonemes=phonemes,
            text=text,
            lang=lang_code,
            lang_name=self.lang_codes.get(lang_code, lang_code)
        )
    
    def process_batch(self, items: list[G2PItem]) -> list[G2PResult]:
        results = []
        
        for item in items:
            if not item.text:
                results.append(G2PResult(
                    phonemes="",
                    text=item.text,
                    lang=item.language.lower(),
                    lang_name="Unknown"
                ))
                continue
            
            try:
                result = self.process_single_item(item.text, item.language)
                results.append(result)
            except Exception as e:
                logger.error(f"G2P error for '{item.text}' ({item.language}): {e}")
                results.append(G2PResult(
                    phonemes="",
                    text=item.text,
                    lang=item.language.lower(),
                    lang_name="Error"
                ))
        
        logger.info(f"G2P batched {len(items)} items, {len([r for r in results if r.phonemes])} successful")
        return results