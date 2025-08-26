import OCRModal from "@/components/OCRModal";

const Index = () => {
  return (
    <main className="min-h-screen bg-gradient-to-br from-accent/10 to-primary/10">
      <section className="container mx-auto flex min-h-screen flex-col items-center justify-center gap-6 px-6 py-16 text-center">
        <header>
          <h1 className="text-4xl font-bold tracking-tight md:text-6xl">
            Extract Text from Images (OCR Magic)
          </h1>
          <p className="mt-4 max-w-2xl text-lg text-muted-foreground md:text-xl">
            Upload an image or paste an image URL — get the detected text, confidence, and processing time instantly in your browser.
          </p>
        </header>
        <div>
          <OCRModal />
        </div>
      </section>
    </main>
  );
};

export default Index;
