# Safety and privacy

HemoTrace is a research and portfolio prototype. Do not use it for diagnosis, treatment, triage, transfusion decisions, or donor recruitment.

- Microscope detections are scoped to one image field. The CBC contract requires separately sourced, unit-bearing measurements. Future screening should report insufficient data whenever required measurements are unavailable.
- Experimental screening defaults to off. Phase 01 serves only local application status. It has no upload, inference, or donor-matching route.
- Use synthetic fixtures or appropriately licensed and de-identified public research data. Keep real patient records, identifiable images, unredacted PDFs, and real donor records out of the application, repository, logs, and test fixtures.
- Use synthetic records for all donor demos. Phase 01 donor objects carry a demo ID, blood group and demo area. They carry no names, contact details, or patient identifiers.
- Keep local datasets, model artifacts, generated outputs, and `.env` out of version control. Review staged files before committing. Use the loopback interface for local development.
