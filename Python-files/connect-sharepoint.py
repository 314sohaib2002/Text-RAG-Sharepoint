import io
import os
from office365.sharepoint.client_context import ClientContext
from office365.runtime.auth.client_credential import ClientCredential
from pypdf import PdfReader

# --- CONFIGURATION ---
SITE_URL = "https://yourtenant.sharepoint.com"
CLIENT_ID = "your-client-id"
CLIENT_SECRET = "your-client-secret"
FOLDER_URL = "/sites/yoursitename/Shared Documents/YourFolder"
OUTPUT_DIR = "./extracted_text"

# Create output directory if it doesn't exist
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 1. Authenticate to SharePoint
ctx = ClientContext(SITE_URL).with_credentials(ClientCredential(CLIENT_ID, CLIENT_SECRET))

# 2. Retrieve files from the folder
target_folder = ctx.web.get_folder_by_server_relative_url(FOLDER_URL)
files = target_folder.files
ctx.load(files)
ctx.execute_query()

for file in files:
    if file.properties["Name"].lower().endswith(".pdf"):
        print(f"Processing: {file.properties['Name']}")
        
        # 3. Download PDF to an in-memory byte stream
        file_content = io.BytesIO()
        file.download(file_content).execute_query()
        file_content.seek(0) # Reset stream pointer to the beginning

        # 4. Extract text using pypdf
        try:
            reader = PdfReader(file_content)
            extracted_text = ""
            for page in reader.pages:
                extracted_text += page.extract_text() + "\n"

            # 5. Save the text to a local .txt file
            text_filename = os.path.splitext(file.properties["Name"])[0] + ".txt"
            with open(os.path.join(OUTPUT_DIR, text_filename), "w", encoding="utf-8") as f:
                f.write(extracted_text)
            print(f"Saved: {text_filename}")

        except Exception as e:
            print(f"Error processing {file.properties['Name']}: {e}")
