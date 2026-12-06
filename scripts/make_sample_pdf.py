"""Generate samples/sample-commercial-lease.pdf, a fictional contract for demos and tests.

All names, addresses and figures are invented.
Run: python scripts/make_sample_pdf.py
"""

from pathlib import Path

import pymupdf

OUT = Path(__file__).resolve().parent.parent / "samples" / "sample-commercial-lease.pdf"

PAGES = [
    """COMMERCIAL LEASE AGREEMENT

This Commercial Lease Agreement ("Agreement") is made on 15 January 2026 between:

LANDLORD: Brightstone Properties Ltd, a company registered in Bangladesh, with its office at House 12, Road 7, Gulshan-1, Dhaka 1212 ("Landlord"); and

TENANT: Nila Textiles Ltd, a company registered in Bangladesh, with its office at 45 Agrabad C/A, Chattogram 4100 ("Tenant").

1. PREMISES
The Landlord leases to the Tenant the commercial space on the 3rd floor of Brightstone Tower, Plot 22, Banani, Dhaka 1213, measuring approximately 4,200 square feet (the "Premises"), to be used only as a textile showroom and office.

2. TERM
The lease begins on 1 February 2026 and ends on 31 January 2029 (the "Term"), unless ended earlier under Clause 9.

3. RENT
3.1 The Tenant shall pay monthly rent of BDT 350,000 (three lakh fifty thousand taka), payable in advance on or before the 5th day of each month.
3.2 Rent increases by 10% on 1 February 2027 and again by 10% on 1 February 2028.
3.3 If rent is paid after the 5th day of the month, the Tenant shall pay a late fee of 2% of the monthly rent for each day of delay, without any upper limit.

4. SECURITY DEPOSIT
The Tenant shall pay a security deposit of BDT 1,400,000 (equal to four months' rent) on or before 25 January 2026. The Landlord may keep the deposit for any reason the Landlord considers reasonable at the end of the Term.""",
    """5. SERVICE CHARGE AND UTILITIES
5.1 The Tenant shall pay a monthly service charge of BDT 40,000 for security, cleaning of common areas and lift maintenance.
5.2 Electricity, gas, water and internet used in the Premises are paid by the Tenant directly to the providers.

6. MAINTENANCE AND REPAIRS
6.1 The Tenant is responsible for all repairs inside the Premises, including structural repairs, roof leaks and damage to the building's main walls, whatever the cause.
6.2 The Landlord is responsible only for repairs to the lifts and the main entrance.

7. ALTERATIONS
The Tenant shall not make any alteration to the Premises without the Landlord's prior written consent. Any improvement made by the Tenant becomes the property of the Landlord at the end of the Term, without compensation.

8. INSURANCE AND INDEMNITY
8.1 The Tenant shall insure the Premises and its contents against fire and theft and give a copy of the policy to the Landlord by 1 March 2026.
8.2 The Tenant shall indemnify the Landlord against all claims, losses and costs connected with the Premises, including those caused by the Landlord's own negligence.

9. TERMINATION
9.1 The Landlord may end this Agreement at any time by giving the Tenant 30 days' written notice.
9.2 The Tenant may end this Agreement only after 31 January 2027, by giving the Landlord 6 months' written notice and paying a termination fee equal to 3 months' rent.
9.3 If the Tenant fails to pay rent for 2 consecutive months, the Landlord may end this Agreement immediately and take possession of the Premises.""",
    """10. RENEWAL
This Agreement renews automatically for a further 3 years on the same terms unless either party gives written notice of non-renewal at least 90 days before the end of the Term, that is, on or before 2 November 2028.

11. ASSIGNMENT
The Tenant shall not assign or sub-let the Premises. The Landlord may transfer this Agreement to any person without the Tenant's consent.

12. NOTICES
All notices must be in writing and delivered by hand or registered post to the addresses stated above.

13. GOVERNING LAW
This Agreement is governed by the laws of Bangladesh.

14. ENTIRE AGREEMENT
This Agreement is the entire agreement between the parties and replaces all earlier discussions.

SIGNED on 15 January 2026

For Brightstone Properties Ltd: Farhan Kabir, Managing Director
For Nila Textiles Ltd: Sadia Rahman, Director

Witness 1: Tanvir Hossain
Witness 2: Mehnaz Akter""",
]


def main() -> None:
    doc = pymupdf.open()
    for i, text in enumerate(PAGES, start=1):
        page = doc.new_page(width=595, height=842)  # A4
        page.insert_textbox(pymupdf.Rect(60, 60, 535, 790), text, fontsize=10.5, fontname="helv")
        page.insert_text((280, 815), f"Page {i} of {len(PAGES)}", fontsize=8, color=(0.4, 0.4, 0.4))
    doc.set_metadata({"title": "Sample Commercial Lease (fictional)", "author": "CaseLens AI"})
    OUT.parent.mkdir(exist_ok=True)
    doc.save(OUT, garbage=4, deflate=True)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
