import logging
from io import BytesIO
from typing import List, Dict, Any, Optional, Union

# For PDF parsing
from pypdf import PdfReader
from pypdf.errors import PdfReadError

# For PDF generation (using the fpdf library, commonly referred to as fpdf2)
from fpdf import FPDF

logger = logging.getLogger(__name__)


class PdfTools:
    """
    A collection of static utility functions for parsing and generating PDF documents.

    These tools enable agents to interact with PDF files by extracting text content
    or creating new PDF reports programmatically, essential for handling various
    hospital documents like patient records, lab results, or discharge summaries.
    """

    @staticmethod
    def extract_text_from_pdf(pdf_bytes: bytes) -> str:
        """
        Extracts all textual content from a PDF document provided as bytes.

        This function reads the PDF content from an in-memory byte stream, then
        iterates through each page to extract its text. Pages are separated by
        two newline characters in the resulting string.

        Args:
            pdf_bytes: The raw byte content of the PDF document.

        Returns:
            A single string containing all extracted text. Returns an empty string
            if the input `pdf_bytes` is empty, not a valid PDF, or contains no extractable text.

        Raises:
            Exception: Captures and logs any unexpected errors during PDF processing.
                       Specific `PdfReadError` for corruption/invalid format is also handled.
        """
        if not pdf_bytes:
            logger.warning("Attempted to extract text from empty PDF bytes. Returning empty string.")
            return ""

        text_content: List[str] = []
        try:
            pdf_file = BytesIO(pdf_bytes)
            reader = PdfReader(pdf_file)
            
            if not reader.pages:
                logger.info("PDF document has no pages to extract text from.")
                return ""

            for page_num in range(len(reader.pages)):
                page = reader.pages[page_num]
                page_text = page.extract_text()
                if page_text:
                    text_content.append(page_text)
                else:
                    logger.debug(f"No text extracted from page {page_num + 1} of the PDF.")

            return "\n\n".join(text_content).strip()

        except PdfReadError as e:
            logger.error(f"Failed to read PDF due to corruption or invalid format: {e}", exc_info=True)
            return ""
        except Exception as e:
            logger.exception(f"An unexpected error occurred during PDF text extraction: {e}")
            return ""

    @staticmethod
    def generate_pdf_report(
        sections: List[Dict[str, Any]],
        title: str = "Hospital Report",
        author: str = "Hospital Multi-Agent System",
        font_name: str = "Helvetica",
        default_font_size: int = 12,
        heading_font_size: int = 16,
    ) -> bytes:
        """
        Generates a PDF report from structured content sections.

        This function creates a multi-page PDF document, applying basic styling
        for headings, paragraphs, lists, and code blocks. It automatically handles
        page breaks.

        Args:
            sections: A list of dictionaries, where each dictionary represents a section
                      of the report. Expected keys for each dictionary:
                      - 'type': (str) The type of content (e.g., 'heading', 'paragraph',
                                'list_item', 'code'). Defaults to 'paragraph'.
                      - 'content' or 'text': (str) The actual text content for the section.
                      - 'level': (int, optional) For 'heading' types, indicates heading level (1, 2, ...).
                                 Lower numbers mean larger headings. Defaults to 1.
            title: The main title of the PDF report, also used as the document title metadata.
            author: The author of the PDF report (metadata).
            font_name: The base font to use (e.g., "Helvetica", "Times").
                       Ensure the chosen font supports the characters used in the content.
            default_font_size: The default font size for body text paragraphs and list items.
            heading_font_size: The base font size for main headings (level 1). Sub-headings
                               will be scaled relative to this.

        Returns:
            The raw byte content of the generated PDF document. Returns an empty `bytes`
            object if an error occurs during generation. Even with empty `sections`,
            a minimal PDF containing only the title will be generated.
        """
        pdf = FPDF()
        pdf.set_author(author)
        pdf.set_title(title)
        pdf.set_auto_page_break(auto=True, margin=15)
        pdf.add_page()
        
        # Main title
        pdf.set_font(font_name, 'B', heading_font_size)
        pdf.cell(0, 10, title, 0, 1, 'C')
        pdf.ln(10) # Add some space after the main title

        if not sections:
            logger.warning("No sections provided for PDF generation, only title will be rendered.")
            # If no sections, just return the PDF with the title
            return pdf.output(dest='S')

        for section in sections:
            content_type = section.get("type", "paragraph").lower()
            text = section.get("content") or section.get("text", "")

            # Ensure text is treated as a string, even if None or other type
            if not isinstance(text, str):
                text = str(text)

            if content_type == "heading":
                level = section.get("level", 1)
                # Adjust font size based on level (level 1 is largest, increasing level makes it smaller)
                # Ensure a minimum size for sub-headings
                current_heading_font_size = max(default_font_size, heading_font_size - (level - 1) * 2)
                pdf.set_font(font_name, 'B', current_heading_font_size)
                pdf.multi_cell(0, 8, text)
                pdf.ln(4) # Space after heading
            elif content_type == "paragraph":
                pdf.set_font(font_name, '', default_font_size)
                pdf.multi_cell(0, 7, text)
                pdf.ln(4) # Space after paragraph
            elif content_type == "list_item":
                pdf.set_font(font_name, '', default_font_size)
                # Indent list items. 'x' parameter moves the current X position.
                pdf.set_x(pdf.l_margin + 10) # Indent 10mm from left margin
                pdf.multi_cell(0, 7, f"- {text}", align='L', border=0, ln=1)
                pdf.ln(2)
            elif content_type == "code":
                # Use a monospace font for code (e.g., Courier) if available
                # Set a light grey background
                pdf.set_font("Courier", '', default_font_size - 2)
                pdf.set_fill_color(240, 240, 240) # RGB for light grey
                pdf.multi_cell(0, 6, text, border=0, fill=True)
                pdf.ln(4)
            else:
                # Fallback to paragraph style for unknown types
                logger.warning(f"Unknown section type '{content_type}'. Rendering as paragraph.")
                pdf.set_font(font_name, '', default_font_size)
                pdf.multi_cell(0, 7, text)
                pdf.ln(4)

        try:
            # FPDF output to string (S) which is raw bytes.
            return pdf.output(dest='S')
        except Exception as e:
            logger.exception(f"Error generating PDF output: {e}")
            return b""


if __name__ == "__main__":
    import asyncio
    import os
    from app.core import logging as core_logging
    # Settings are not directly used in PdfTools, but logging setup uses it.

    # Setup basic logging for the test
    core_logging.setup_logging()

    async def main_test_pdf_tools():
        """
        Main function to run comprehensive tests for the PdfTools class.
        """
        print("\n--- PdfTools Module Test Start ---")

        # --- Test 1: Generate a detailed PDF report ---
        print("\n--- Test 1: Generate PDF Report with Sections ---")
        report_sections = [
            {"type": "heading", "level": 1, "text": "Patient Discharge Summary"},
            {"type": "paragraph", "text": "This document summarizes the discharge plan and final instructions for Patient ID: PAT-98765. Please read carefully."},
            {"type": "heading", "level": 2, "text": "Patient Information"},
            {"type": "paragraph", "text": "Name: John Smith\nDate of Birth: 1980-12-01\nAdmission Date: 2023-11-10\nDischarge Date: 2023-11-15\nAttending Physician: Dr. Emily White"},
            {"type": "heading", "level": 2, "text": "Primary Diagnosis"},
            {"type": "paragraph", "text": "Community-Acquired Pneumonia (ICD-10: J18.9). Condition improved with treatment."},
            {"type": "heading", "level": 3, "text": "Discharge Medications"},
            {"type": "list_item", "text": "Azithromycin 250mg, 1 tablet daily for 5 days. Start today."},
            {"type": "list_item", "text": "Ibuprofen 400mg, as needed for fever or pain, every 6-8 hours. Do not exceed 3 doses in 24 hours."},
            {"type": "list_item", "text": "Multivitamin, 1 tablet daily."},
            {"type": "heading", "level": 3, "text": "Follow-up Instructions"},
            {"type": "paragraph", "text": "1. Schedule an appointment with your primary care physician within 7 days for a check-up."},
            {"type": "paragraph", "text": "2. Avoid strenuous activities for at least two weeks. Gradually increase activity as tolerated."},
            {"type": "paragraph", "text": "3. Maintain good hand hygiene and avoid contact with individuals who are sick."},
            {"type": "heading", "level": 2, "text": "Emergency Contact"},
            {"type": "paragraph", "text": "If you experience worsening shortness of breath, high fever (above 101.5°F), or severe chest pain, please proceed to the nearest emergency department or call 911 immediately."},
            {"type": "code", "text": "def patient_status_check(temperature, oxygen_saturation):\n    if temperature > 38.5 and oxygen_saturation < 92:\n        return 'Critical'\n    elif temperature > 37.5:\n        return 'Feverish'\n    else:\n        return 'Stable'\n"},
            {"type": "paragraph", "text": "We wish you a speedy recovery!"},
        ]

        output_filename_1 = "test_discharge_summary.pdf"
        try:
            generated_pdf_bytes_1 = PdfTools.generate_pdf_report(
                sections=report_sections,
                title="John Smith - Discharge Summary",
                author="Hospital Management System"
            )
            with open(output_filename_1, "wb") as f:
                f.write(generated_pdf_bytes_1)
            print(f"Generated PDF saved to {output_filename_1}. Size: {len(generated_pdf_bytes_1)} bytes.")
            assert len(generated_pdf_bytes_1) > 1000, "Generated PDF should have significant size for detailed content."

        except Exception as e:
            logger.error(f"Error during PDF generation test (Detailed): {e}", exc_info=True)
            print(f"Test failed for detailed PDF generation.")
        print("-" * 30)

        # --- Test 1a: Generate PDF with empty sections ---
        print("\n--- Test 1a: Generate PDF Report with Empty Sections ---")
        output_filename_empty = "test_empty_report.pdf"
        try:
            empty_pdf_bytes = PdfTools.generate_pdf_report(sections=[], title="Empty Hospital Report")
            with open(output_filename_empty, "wb") as f:
                f.write(empty_pdf_bytes)
            print(f"Generated empty sections PDF saved to {output_filename_empty}. Size: {len(empty_pdf_bytes)} bytes.")
            assert len(empty_pdf_bytes) > 0, "Empty sections should still generate a minimal PDF with just title."
        except Exception as e:
            logger.error(f"Error during PDF generation test (Empty Sections): {e}", exc_info=True)
            print(f"Test failed for empty sections PDF generation.")
        print("-" * 30)

        # --- Test 2: Extract text from PDF ---
        print("\n--- Test 2: Extract Text from Generated PDF ---")
        if 'generated_pdf_bytes_1' in locals() and generated_pdf_bytes_1:
            try:
                extracted_text = PdfTools.extract_text_from_pdf(generated_pdf_bytes_1)
                print(f"Extracted text (first 500 chars):\n---\n{extracted_text[:500]}...\n---")
                assert "Patient Discharge Summary" in extracted_text
                assert "John Smith" in extracted_text
                assert "Azithromycin 250mg" in extracted_text
                assert "function calculateDosage" in extracted_text # From the 'code' section
                assert "Community-Acquired Pneumonia" in extracted_text
                print("Text extraction successful and content verified from generated PDF.")
            except Exception as e:
                logger.error(f"Error during PDF extraction test (Generated PDF): {e}", exc_info=True)
                print(f"Test failed for extracting text from generated PDF.")
        else:
            print("Skipping text extraction test as no detailed PDF was successfully generated.")
        print("-" * 30)

        # --- Test 2a: Extract text from an empty/invalid PDF ---
        print("\n--- Test 2a: Extract Text from Empty/Invalid PDF ---")
        try:
            empty_text_result = PdfTools.extract_text_from_pdf(b"")
            print(f"Extracted text from empty bytes: '{empty_text_result}'")
            assert empty_text_result == "", "Extraction from empty bytes should return an empty string."

            # A minimal, valid PDF structure but with no actual textual content
            invalid_pdf_bytes = b"%PDF-1.4\n1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n2 0 obj<</Type/Pages/Count 0>>endobj\nxref\n0 3\n0000000000 65535 f\n0000000009 00000 n\n0000000074 00000 n\ntrailer<</Size 3/Root 1 0 R>>startxref\n150\n%%EOF"
            invalid_pdf_text_result = PdfTools.extract_text_from_pdf(invalid_pdf_bytes)
            print(f"Extracted text from minimal (no content) PDF: '{invalid_pdf_text_result}'")
            assert invalid_pdf_text_result == "", "Extraction from minimal PDF (no content) should return an empty string."

        except Exception as e:
            logger.error(f"Error during PDF extraction test (Empty/Invalid): {e}", exc_info=True)
            print(f"Test failed for extracting text from empty/invalid PDF.")
        print("-" * 30)
        
        # --- Test 3: Cleanup generated files ---
        print("\n--- Test 3: Cleaning up generated files ---")
        for filename in [output_filename_1, output_filename_empty]:
            if os.path.exists(filename):
                os.remove(filename)
                print(f"Cleaned up {filename}")
        print("-" * 30)

        print("\n--- PdfTools Module Test End ---")

    # Run the asynchronous test function
    asyncio.run(main_test_pdf_tools())
