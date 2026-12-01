from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Preformatted
import os

def convert_txt_to_pdf(txt_path, pdf_path):
    doc = SimpleDocTemplate(pdf_path, pagesize=letter)
    styles = getSampleStyleSheet()
    story = []
    
    # Read the text file
    with open(txt_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # Add content as preformatted text to preserve formatting
    pre = Preformatted(content, styles['Code'])
    story.append(pre)
    
    doc.build(story)
    print(f"PDF created: {pdf_path}")

if __name__ == "__main__":
    txt_path = "GPT_MODEL_COMPLETE_GUIDE.txt"
    pdf_path = "GPT_MODEL_COMPLETE_GUIDE.pdf"
    convert_txt_to_pdf(txt_path, pdf_path)
