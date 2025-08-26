import { useMemo, useRef, useState } from "react";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
  DialogTrigger,
} from "@/components/ui/dialog";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { AspectRatio } from "@/components/ui/aspect-ratio";
import { toast } from "@/hooks/use-toast";
import { Clipboard, Link as LinkIcon, Loader2, Upload, Wand2 } from "lucide-react";
import { runOCR, type OCRResult } from "@/lib/ocr";

export default function OCRModal() {
  const [open, setOpen] = useState(false);
  const [imageFile, setImageFile] = useState<File | null>(null);
  const [imageUrl, setImageUrl] = useState("");
  
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<OCRResult | null>(null);

  const objectUrlRef = useRef<string | null>(null);

  const hasImage = !!imageFile || !!imageUrl.trim();

  const effectivePreview = useMemo(() => {
    if (imageFile) {
      if (objectUrlRef.current) URL.revokeObjectURL(objectUrlRef.current);
      const url = URL.createObjectURL(imageFile);
      objectUrlRef.current = url;
      return url;
    }
    return imageUrl || null;
  }, [imageFile, imageUrl]);

  const handleFileChange = (f: File | null) => {
    setResult(null);
    setImageFile(f);
    if (f) setImageUrl("");
  };

  const handleUrlChange = (url: string) => {
    setResult(null);
    setImageUrl(url);
    if (url) setImageFile(null);
  };

  const handleExtract = async () => {
    if (!hasImage) {
      toast({ title: "No image provided", description: "Upload a file or paste an image URL first." });
      return;
    }
    try {
      setLoading(true);
      const ocr = await runOCR({ file: imageFile ?? undefined, url: imageUrl || undefined });
      setResult(ocr);
      toast({ title: "OCR complete", description: "Text extracted successfully." });
    } catch (e: any) {
      console.error(e);
      toast({ title: "OCR failed", description: e?.message ?? "We couldn't process the image." });
    } finally {
      setLoading(false);
    }
  };

  const handleCopy = async () => {
    if (!result?.text) return;
    await navigator.clipboard.writeText(result.text);
    toast({ title: "Copied", description: "Extracted text copied to clipboard." });
  };

  const handleClear = () => {
    setImageFile(null);
    setImageUrl("");
    setResult(null);
    
    if (objectUrlRef.current) URL.revokeObjectURL(objectUrlRef.current);
    objectUrlRef.current = null;
  };

  return (
    <Dialog open={open} onOpenChange={setOpen}>
      <DialogTrigger asChild>
        <Button variant="hero" size="lg" aria-label="Open OCR Modal">
          <Wand2 className="opacity-90" />
          Open OCR Modal
        </Button>
      </DialogTrigger>
      <DialogContent className="sm:max-w-3xl">
        <DialogHeader>
          <DialogTitle>Extract Text from Image</DialogTitle>
          <DialogDescription>
            Upload an image or paste an image URL. We will extract the text inside it right in your browser.
          </DialogDescription>
        </DialogHeader>

        <section className="grid gap-5 md:grid-cols-2">
          <div className="space-y-4">
            <div className="space-y-2">
              <Label htmlFor="image-file" className="flex items-center gap-2">
                <Upload /> Image file
              </Label>
              <Input
                id="image-file"
                type="file"
                accept="image/*"
                onChange={(e) => handleFileChange(e.target.files?.[0] ?? null)}
                aria-label="Upload image file for OCR"
              />
            </div>

            <div className="space-y-2">
              <Label htmlFor="image-url" className="flex items-center gap-2">
                <LinkIcon /> or Image URL
              </Label>
              <Input
                id="image-url"
                placeholder="https://example.com/image.png"
                value={imageUrl}
                onChange={(e) => handleUrlChange(e.target.value)}
                aria-label="Paste image URL for OCR"
              />
            </div>

            <div className="flex items-center gap-3">
              <Button onClick={handleExtract} disabled={loading || !hasImage} aria-label="Extract text from image">
                {loading ? (
                  <>
                    <Loader2 className="animate-spin" /> Processing...
                  </>
                ) : (
                  <>
                    <Wand2 /> Extract Text
                  </>
                )}
              </Button>
              <Button variant="outline" onClick={handleClear} disabled={loading} aria-label="Clear image input">
                Clear
              </Button>
            </div>
          </div>

          <div className="space-y-3">
            <Label>Preview</Label>
            <Card>
              <CardContent className="p-0">
                <AspectRatio ratio={16 / 9}>
                  {effectivePreview ? (
                    // eslint-disable-next-line @next/next/no-img-element
                    <img
                      src={effectivePreview}
                      alt="Image to extract text with OCR"
                      loading="lazy"
                      decoding="async"
                      className="h-full w-full rounded-md object-contain"
                    />
                  ) : (
                    <div className="flex h-full w-full items-center justify-center text-sm text-muted-foreground">
                      No image selected
                    </div>
                  )}
                </AspectRatio>
              </CardContent>
            </Card>
          </div>
        </section>

        {result && (
          <section className="mt-4 grid gap-3">
            <Card>
              <CardHeader className="flex flex-row items-center justify-between">
                <CardTitle className="text-base">Detected Text</CardTitle>
                <Button size="sm" variant="secondary" onClick={handleCopy} aria-label="Copy extracted text">
                  <Clipboard /> Copy
                </Button>
              </CardHeader>
              <CardContent>
                <pre className="whitespace-pre-wrap break-words text-sm leading-relaxed">
                  {result.text.trim() || "(No text detected)"}
                </pre>
              </CardContent>
            </Card>
            <div className="flex flex-wrap items-center gap-3 text-sm text-muted-foreground">
              <span>Confidence: <strong className="text-foreground">{result.confidence.toFixed(1)}%</strong></span>
              <span>Processing time: <strong className="text-foreground">{(result.elapsedMs / 1000).toFixed(2)}s</strong></span>
            </div>
          </section>
        )}
      </DialogContent>
    </Dialog>
  );
}
