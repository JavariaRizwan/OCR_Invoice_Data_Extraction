An OCR invoice data extraction project using the SROIE v2 dataset automates converting scanned receipt images into structured key-value data (specifically extracting the company name, date, address, and total amount).

CRNN (CNN + BiLSTM + CTC) OCR for scanned receipts on SROIE v2: 1.7% character error rate and 89.6% line exact-match on the full test set. Extracts date and total with simple rules.

I built an OCR model that reads the text lines on scanned receipts from the SROIE dataset. It uses a CRNN: a CNN extracts image features, a bidirectional LSTM models the character sequence, and CTC loss lets it learn without character-level alignment. The first version only predicted blanks, so I debugged the gradients and fixed it with batch normalisation and longer sequence slices. On the full test set (18,704 lines) it reaches a 1.7% character error rate and reads 89.6% of lines exactly right. Simple rules then pull the date and total from the recognised text.
