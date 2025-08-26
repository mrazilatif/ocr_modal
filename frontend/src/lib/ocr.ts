import Tesseract from "tesseract.js";

export type OCRSource = { file?: File; url?: string };
export type OCRResult = {
  text: string;
  confidence: number; // 0-100
  elapsedMs: number;
};

export async function runOCR(source: OCRSource): Promise<OCRResult> {
  if (!source.file && !source.url) {
    throw new Error("Please provide an image file or a valid image URL.");
  }

  const started = performance.now();

  let imageInput: string | File | Blob = "";
  let revokeUrl: string | null = null;

  try {
    if (source.file) {
      imageInput = source.file;
    } else if (source.url) {
      // Try to fetch as blob to mitigate some CORS/image decoding issues
      const res = await fetch(source.url, { mode: "cors" });
      if (!res.ok) throw new Error("Failed to fetch the image URL.");
      const blob = await res.blob();
      const objectUrl = URL.createObjectURL(blob);
      imageInput = objectUrl;
      revokeUrl = objectUrl;
    }

    const { data } = await Tesseract.recognize(imageInput as any, "eng");

    const elapsedMs = Math.max(0, Math.round(performance.now() - started));

    return {
      text: data.text || "",
      confidence: typeof data.confidence === "number" ? data.confidence : 0,
      elapsedMs,
    };
  } finally {
    if (revokeUrl) URL.revokeObjectURL(revokeUrl);
  }
}
